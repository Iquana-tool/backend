"""WebSocket message handlers for the annotation session.

Each handler is a thin adapter: it parses ``client_msg.data``, resolves session context
from ``state``, delegates the actual work to the reusable operations in
``app.services.annotation_session.operations`` (for AI inference) or to the ``*_db``
service modules (for persistence), and sends a ``ServerMessage`` back to the client.
"""

from dataclasses import dataclass
from logging import getLogger
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi.websockets import WebSocket
from iquana_toolbox.inference import nms
from iquana_toolbox.schemas.database.contours import Contour
from iquana_toolbox.schemas.networking.websockets.annotation_session import (
    ServerMessageType,
    ServerMessage,
    ClientMessage,
)
from iquana_toolbox.schemas.prompts import Prompts

from app.database import get_context_session
from app.database.contours import Contours
from app.database.ai_suggestions import SuggestionSource
from app.database.masks import Masks
from app.database.labels import Labels
from app.routes.websockets.messaging import send_msg
from app.services.ai_services.instance_suggestion import SuggestionService
from app.services.ai_services.instance_segmentation import InstanceSegmentationService
from app.services.ai_services.prompted_segmentation import PromptedSegmentationService
from app.services.annotation_session.operations import (
    assign_hierarchy_parents,
    parent_region_masks,
    filter_exemplar_overlaps,
    run_suggestion_segmentation,
    run_instance_segmentation,
    run_prompted_segmentation,
)
from app.schemas.permissions import Permission
from app.services import ai_tools, hierarchy_cache, image_status, model_label_mapping, provenance
from app.services.ai_tools import AiTool
from app.services.activity_log.emit import emit_ai
from app.services.annotation_session.state import AnnotationSessionState, Backends
from app.services.auth import load_user
from app.services.permissions import dataset_id_for_image
from app.services.database_access import annotation_history as history_db
from app.services.database_access import contours as contours_db
from app.services.database_access import labels as labels_db
from app.services.database_access import masks as masks_db

logger = getLogger(__name__)

# Accepted instance-segmentation predictions arrive one at a time. Re-running a model
# should keep the first saved outline instead of letting hierarchy fitting cut the new
# one into a crescent around it -- the interactive counterpart of batch inference's
# patch-mode suppression, and like it independent of which model predicted.
_DUPLICATE_INTERSECTION_THRESHOLD = 0.3
_PAIR_RASTER_SIZE = 512


def _intersection_over_smaller(first: Contour, second: Contour) -> float:
    """Return overlap / smaller area using a pair-local raster for small outlines.

    A whole-image raster undersamples tiny polyps, while IoU misses a smaller or
    shifted prediction that mostly lands inside an existing outline. The pair's
    shared bounding box is normalized onto a bounded raster, preserving detail
    without allocating a full-image-sized mask.
    """
    first_points = np.asarray(list(zip(first.x, first.y)), dtype=np.float64)
    second_points = np.asarray(list(zip(second.x, second.y)), dtype=np.float64)
    if (len(first_points) < 3 or len(second_points) < 3
            or not np.isfinite(first_points).all() or not np.isfinite(second_points).all()):
        return 0.0

    first_min, first_max = first_points.min(axis=0), first_points.max(axis=0)
    second_min, second_max = second_points.min(axis=0), second_points.max(axis=0)
    if np.any(first_max < second_min) or np.any(second_max < first_min):
        return 0.0

    all_points = np.vstack((first_points, second_points))
    lower, upper = all_points.min(axis=0), all_points.max(axis=0)
    span = upper - lower
    if np.any(span <= 0):
        return 0.0

    def local_mask(contour: Contour, points: np.ndarray) -> np.ndarray:
        normalized = (points - lower) / span
        local = contour.model_copy(update={
            "x": normalized[:, 0].tolist(),
            "y": normalized[:, 1].tolist(),
        })
        return local.to_binary_mask(
            height=_PAIR_RASTER_SIZE,
            width=_PAIR_RASTER_SIZE,
        )

    first_mask = local_mask(first, first_points)
    second_mask = local_mask(second, second_points)
    first_area = int(np.count_nonzero(first_mask))
    second_area = int(np.count_nonzero(second_mask))
    smaller_area = min(first_area, second_area)
    if smaller_area == 0:
        return 0.0
    intersection = int(np.count_nonzero(first_mask & second_mask))
    return intersection / smaller_area


def session_user(state: AnnotationSessionState, db):
    """Reload the session's authenticated user, with their current permissions.

    Permissions are re-read per message rather than cached on the session, so
    revoking someone's access takes effect on their next action instead of only
    when they next reconnect.
    """
    return load_user(state.user_id, db)


async def _deny(websocket: WebSocket, client_msg: ClientMessage, permission: Permission):
    """Refuse one action without tearing down the session."""
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.ERROR,
        success=False,
        message=f"You do not have permission to do this ({permission.value}).",
        data=None,
    ))


def _mask_state(state: AnnotationSessionState) -> dict:
    """The current image's mask id and workflow status, for the workspace status pill.

    Returns nulls for a session that is not pointed at an image yet.
    """
    if state.mask_id is None:
        return {"mask_id": None, "mask_status": None, "phase_status": None}
    with get_context_session() as db:
        mask_db = db.query(Masks).filter_by(id=state.mask_id).first()
        # The workspace pill shows where the *image* stands, so this is the
        # combined Calibrate/Annotate/Review status plus the breakdown behind it.
        image_state = image_status.status_for_mask(db, mask_db) if mask_db else None
    return {
        "mask_id": state.mask_id,
        "mask_status": image_state["status"] if image_state else None,
        "phase_status": image_state["phases"] if image_state else None,
    }


async def _tool_switched_off(websocket: WebSocket, client_msg: ClientMessage,
                             state: AnnotationSessionState, tool: AiTool) -> bool:
    """Refuse an AI request when the dataset has that tool switched off.

    Returns True (after telling the client) when the request must stop here.
    """
    dataset_id = getattr(state, "dataset_id", None)
    if dataset_id is None:
        return False
    with get_context_session() as db:
        enabled = ai_tools.is_enabled(dataset_id, tool, db)
    if enabled:
        return False
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.ERROR,
        success=False,
        message=ai_tools.disabled_message(tool),
        data={"disabled_tool": tool.value},
    ))
    return True


async def send_objects(websocket: WebSocket, state: AnnotationSessionState, message_id: str):
    """Send the current image's full contour hierarchy and remember it on the session.

    The hierarchy comes from the read-through cache, and is therefore shared with any
    other session showing the same mask. Handlers must treat ``state.contour_hierarchy``
    as read-only; anything that changes contours goes through the database-access layer,
    which invalidates the cache entry.
    """
    if state.mask_id is None:
        return
    with get_context_session() as db:
        hierarchy, payload = await masks_db.get_cached_contour_hierarchy_of_mask(state.mask_id, db)
    state.contour_hierarchy = hierarchy
    await send_msg(
        websocket,
        ServerMessage(
            id=message_id,
            type=ServerMessageType.OBJECTS,
            success=True,
            message=f"Retrieved annotations",
            data=payload,
        )
    )


async def startup(websocket: WebSocket, state: AnnotationSessionState):
    """Function to be called at the start of an annotation session. Any initialization code can be placed here.

    Runs once per socket, not once per image: the AI backends are health-checked here and
    stay registered for as long as the connection lives, however many images the client
    steps through (see :func:`handle_switch_image`).
    """
    logger.info("Initializing annotation session for %s.", state.user_id)
    # Check for running backends
    await state.check_and_register_backend(PromptedSegmentationService(), Backends.PROMPTED_SEGMENTATION.value)
    await state.check_and_register_backend(SuggestionService(), Backends.SUGGESTION_SEGMENTATION.value)
    await state.check_and_register_backend(InstanceSegmentationService(), Backends.INSTANCE_SEGMENTATION.value)

    await send_msg(
        websocket,
        ServerMessage(
            id="0",
            type=ServerMessageType.SESSION_INITIALIZED,
            success=len(state._failed_backends) == 0,
            message=f"Annotation session initialized."
                    f"\nRunning backends: {list(state._running_backends.keys())}"
                    f"\nFailed initializations: {list(state._failed_backends.keys())}",
            data={
                "running": list(state._running_backends.keys()),
                "failed": list(state._failed_backends.keys()),
                **_mask_state(state),
            }
        )
    )

    logger.info("Annotation session initialized.")
    # A socket opened with an image in its URL gets that image's objects straight away.
    # One opened per user instead waits for the first switch_image.
    await send_objects(websocket, state, message_id="1")


async def handle_switch_image(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Point the session at a different image.

        This exists so that stepping through a dataset does not tear the socket down and
        rebuild it: reconnecting re-ran authentication, three backend health checks and the
        model preloading before the first contour could even be requested. Switching keeps
        all of that and only swaps the per-image state.

        Permissions are re-checked here rather than trusted from connection time, because
        the new image may live in another dataset entirely.
    """
    # Coerced rather than trusted: JSON has no integer type distinct from a numeric
    # string, and a string id would reach the database as one and fail there instead of
    # here, where the message can say what was actually wrong.
    try:
        image_id = int(client_msg.data.get("image_id"))
    except (TypeError, ValueError):
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="switch_image requires a numeric image_id.",
            data=None,
        ))
        return

    with get_context_session() as db:
        dataset_id = dataset_id_for_image(image_id, db)
        if dataset_id is None:
            await send_msg(websocket, ServerMessage(
                id=client_msg.id,
                type=ServerMessageType.ERROR,
                success=False,
                message=f"Unknown image {image_id}.",
                data=None,
            ))
            return
        user = session_user(state, db)
        if user is None or not user.has_permission(dataset_id, Permission.ANNOTATION_CREATE):
            await _deny(websocket, client_msg, Permission.ANNOTATION_CREATE)
            return

    state.switch_to_image(image_id, dataset_id)

    # The client blocks its canvas on this reply, so it is sent before the contours: the
    # spinner it shows needs to know which mask it is waiting for.
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.IMAGE_SWITCHED,
        success=True,
        message=f"Switched to image {image_id}.",
        data={
            "image_id": image_id,
            "running": list(state._running_backends.keys()),
            "failed": list(state._failed_backends.keys()),
            **_mask_state(state),
        },
    ))

    # A distinct id: the client's pending request was already resolved by the reply above.
    await send_objects(websocket, state, message_id=f"{client_msg.id}_objects")


async def handle_focus_image(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle the client sending a focus image request"""
    focussed_contour_id = client_msg.data.get("focussed_contour_id")
    successful = await state.focus_contour(focussed_contour_id)
    if successful:
        message_type = ServerMessageType.SUCCESS
        message = "All services focussed!"
    else:
        message_type = ServerMessageType.ERROR
        message = f"Failed to focus any service!"
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=message_type,
        success=successful,
        message=message,
        data=None
    ))


async def handle_unfocus_image(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle the client unfocussing."""
    successful, unsuccessful = await state.unfocus_contour()
    if len(unsuccessful) == 0:
        message_type = ServerMessageType.SUCCESS
        message = "All services unfocussed!"
    elif len(successful) == 0:
        message_type = ServerMessageType.ERROR
        message = f"Failed to unfocus any service!"
    else:
        message_type = ServerMessageType.WARNING
        message = f"Failed to unfocus some services! Failed services: {unsuccessful}"
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=message_type,
        success=len(unsuccessful) == 0,
        message=message,
        data=None
    ))


async def handle_select_refinement_object(websocket: WebSocket, client_msg: ClientMessage,
                                          state: AnnotationSessionState):
    """ Handle the client selecting an object for refinement."""
    refinement_contour_id = client_msg.data.get("contour_id")
    state.refinement_contour_id = refinement_contour_id
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.SUCCESS,
        success=True,
        message=f"Selected contour {refinement_contour_id} for refinement.",
        data=None
    ))


async def handle_unselect_refinement_object(websocket: WebSocket, client_msg: ClientMessage,
                                            state: AnnotationSessionState):
    """ Handle the client unselecting an object for refinement."""
    state.refinement_contour_id = None
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.SUCCESS,
        success=True,
        message=f"Unselected contour for refinement.",
        data=None
    ))


def _is_point_in_polygon(px: float, py: float, poly_x: list[float], poly_y: list[float]) -> bool:
    inside = False
    n = len(poly_x)
    if n < 3 or len(poly_y) != n:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        intersect = ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


def _contour_spatially_contains(parent: Any, child: Any) -> bool:
    px = getattr(parent, "x", None) or []
    py = getattr(parent, "y", None) or []
    cx_list = getattr(child, "x", None) or []
    cy_list = getattr(child, "y", None) or []
    if len(px) < 3 or len(py) != len(px) or not cx_list or not cy_list:
        return False
    cx = sum(cx_list) / len(cx_list)
    cy = sum(cy_list) / len(cy_list)
    return _is_point_in_polygon(cx, cy, px, py)


def _polygon_area(poly_x: list[float], poly_y: list[float]) -> float:
    n = len(poly_x)
    if n < 3 or len(poly_y) != n:
        return 0.0
    area = 0.0
    j = n - 1
    for i in range(n):
        area += (poly_x[j] + poly_x[i]) * (poly_y[j] - poly_y[i])
        j = i
    return abs(area) / 2.0


def _contour_area(c: Any) -> float:
    area = getattr(c, "area", None)
    if area is not None and isinstance(area, (int, float)):
        return float(area)
    x = getattr(c, "x", None) or []
    y = getattr(c, "y", None) or []
    return _polygon_area(x, y)


def _get_label_ancestors(
    db: Any,
    dataset_id: int | None,
    label_id: int | None,
    state: Any = None,
) -> tuple[set[int], dict[int, int]]:
    """Return (allowed_ancestor_ids, ancestor_distance_map) for label_id in dataset_id.

    Distance is 0 for immediate parent, 1 for grandparent, etc.
    Guarded against cyclic hierarchies.
    """
    if label_id is None:
        return set(), {}

    parent_by_id: dict[int, int | None] = {}

    if hasattr(state, "label_parents") and isinstance(state.label_parents, dict):
        parent_by_id = state.label_parents
    elif db is not None and hasattr(db, "query") and dataset_id is not None:
        try:
            parent_by_id = dict(
                db.query(Labels.id, Labels.parent_id).filter(Labels.dataset_id == dataset_id).all()
            )
        except Exception:
            parent_by_id = {}

    if not parent_by_id:
        return set(), {}

    ancestors: set[int] = set()
    ancestor_distance: dict[int, int] = {}
    visited: set[int] = set()
    dist = 0
    curr = parent_by_id.get(label_id)
    while curr is not None:
        if curr in visited or curr not in parent_by_id:
            break
        visited.add(curr)
        ancestors.add(curr)
        ancestor_distance[curr] = dist
        dist += 1
        curr = parent_by_id.get(curr)
    return ancestors, ancestor_distance


@dataclass
class _ObjectToAdd:
    """One object of an add request, checked and ready to save - or why it is not."""
    contour: Contour | None = None
    source: str = provenance.MANUAL
    model_key: str | None = None
    use_hierarchy: bool = True
    error: str | None = None  # rejected outright
    duplicate: bool = False  # an existing object already covers it


async def _prepare_object_add(data: dict, state: AnnotationSessionState,
                              hierarchy=None) -> _ObjectToAdd:
    """Validate one object of an add request and resolve its parent.

    Args:
        data: The object as the client sent it (a ``Contour`` plus ``use_hierarchy``,
            ``source``, ``model_key`` and ``added_by``).
        hierarchy: The mask's current hierarchy when the caller keeps one across a
            batch. Without it, a fresh one is loaded where the checks need it.
    """
    # data is already a parsed dict (the WebSocket layer decodes the JSON envelope),
    # so validate it as an object — not as a JSON string.
    contour = Contour.model_validate(data)
    use_hierarchy = data.get("use_hierarchy", True)
    if not isinstance(use_hierarchy, bool) or (not use_hierarchy and contour.children):
        return _ObjectToAdd(
            error="use_hierarchy must be a boolean; independent objects must be saved individually.")
    if not use_hierarchy:
        contour.parent_id = None

    source = data.get("source")
    if not source:
        source = provenance.MANUAL
    model_key = data.get("model_key")
    added_by = data.get("added_by")
    # Provenance feeds the suggestion statistics, so a client may only claim a known origin,
    # and an AI origin only together with the model behind it.
    provenance_error = None
    if source != provenance.MANUAL and source not in provenance.AI_SOURCES:
        provenance_error = f"Unknown object source '{source}'."
    elif source in provenance.AI_SOURCES and not model_key:
        provenance_error = f"An object from '{source}' needs the model_key that produced it."
    elif source == provenance.MANUAL and model_key:
        provenance_error = "A manually drawn object cannot name a model_key."
    if provenance_error:
        return _ObjectToAdd(error=provenance_error)
    is_instance_prediction = source == SuggestionSource.INSTANCE_SEGMENTATION

    is_manual = (
        source == provenance.MANUAL
        and not model_key
        and (added_by is None or added_by in provenance.MANUAL_ADDED_BY)
    )

    if is_manual:
        # Preserve normal manual drawing focus behavior
        if use_hierarchy and contour.parent_id is None and state.focussed_contour_id is not None:
            contour.parent_id = state.focussed_contour_id
    else:
        # Model / AI results: validate explicit parents against dataset label ancestry
        # and spatial containment. If parent_id is missing (or invalid), resolve via
        # valid focused contour or fallback containing objects only when focus mode is active.
        hierarchy_is_fresh = False
        allowed_ancestors: set[int] = set()
        ancestor_distance: dict[int, int] = {}

        needs_parent_check = (
            is_instance_prediction
            or contour.parent_id is not None
            or getattr(state, "focussed_contour_id", None) is not None
        )
        if needs_parent_check:
            with get_context_session() as db:
                if hierarchy is not None:
                    hierarchy_is_fresh = True
                elif getattr(state, "mask_id", None) is not None:
                    try:
                        hierarchy = await masks_db.get_contour_hierarchy_of_mask(state.mask_id, db)
                        state.contour_hierarchy = hierarchy
                        hierarchy_is_fresh = True
                    except Exception:
                        hierarchy = getattr(state, "contour_hierarchy", None)
                else:
                    hierarchy = getattr(state, "contour_hierarchy", None)

                dataset_id = getattr(state, "dataset_id", None)
                if dataset_id is None and getattr(state, "image_id", None) is not None:
                    try:
                        dataset_id = dataset_id_for_image(state.image_id, db)
                    except Exception:
                        pass
                if dataset_id is None and getattr(state, "image_db", None) is not None:
                    dataset_id = getattr(state.image_db, "dataset_id", None)
                if (
                    dataset_id is None
                    and not (hasattr(state, "label_parents") and isinstance(state.label_parents, dict))
                    and getattr(state, "mask_id", None) is not None
                ):
                    if hasattr(db, "get"):
                        try:
                            mask_row = db.get(Masks, state.mask_id)
                            if mask_row is not None and mask_row.image_id is not None:
                                dataset_id = dataset_id_for_image(mask_row.image_id, db)
                        except Exception:
                            pass

                allowed_ancestors, ancestor_distance = _get_label_ancestors(
                    db, dataset_id, contour.label_id, state=state
                )

            # 1. Validate explicit parent_id if provided on the model result
            if use_hierarchy and contour.parent_id is not None:
                parent_candidate = (
                    hierarchy.id_to_contour.get(contour.parent_id)
                    if hierarchy and hasattr(hierarchy, "id_to_contour")
                    else None
                )
                if (
                    parent_candidate is None
                    or parent_candidate.label_id not in allowed_ancestors
                    or not _contour_spatially_contains(parent_candidate, contour)
                ):
                    # Explicit parent is invalid (e.g. root-level polyp assigned to unrelated fragment,
                    # same-label contour, parent doesn't contain child, or parent doesn't exist).
                    contour.parent_id = None

            # 2. If parent_id is missing (or was invalidated above) and focus mode is active,
            # resolve via allowed ancestors and spatial containment
            if use_hierarchy and contour.parent_id is None and getattr(state, "focussed_contour_id", None) is not None:
                focused_id = getattr(state, "focussed_contour_id", None)
                focused_parent = (
                    hierarchy.id_to_contour.get(focused_id)
                    if hierarchy and focused_id is not None and hasattr(hierarchy, "id_to_contour")
                    else None
                )
                if (
                    focused_parent is not None
                    and focused_parent.label_id in allowed_ancestors
                    and _contour_spatially_contains(focused_parent, contour)
                ):
                    contour.parent_id = focused_id
                elif hierarchy is not None and getattr(hierarchy, "id_to_contour", None) and allowed_ancestors:
                    candidates = [
                        candidate for cid, candidate in hierarchy.id_to_contour.items()
                        if (focused_id is None or cid != focused_id)
                        and candidate.label_id in allowed_ancestors
                        and _contour_spatially_contains(candidate, contour)
                    ]
                    if candidates:
                        candidates.sort(
                            key=lambda c: (
                                ancestor_distance.get(c.label_id, 999),
                                _contour_area(c),
                            )
                        )
                        contour.parent_id = candidates[0].id

        # Patch/Add model predictions arrive one at a time, so check a fresh
        # hierarchy for every request. Compare same-label predictions across all
        # parent branches: a polyp can be attached through different valid ancestor
        # levels, while its label still identifies the instance class. Existing
        # contours win when at least 30% of the smaller outline overlaps; this
        # catches shifted or smaller cross-model duplicates that IoU undercounts.
        # Manual contours and other models retain the normal fitting path.
        if is_instance_prediction and hierarchy_is_fresh:
            existing_same_label = hierarchy.label_id_to_contours.get(contour.label_id, [])
            duplicate = any(
                _intersection_over_smaller(contour, existing)
                >= _DUPLICATE_INTERSECTION_THRESHOLD
                for existing in existing_same_label
            )
            if duplicate:
                return _ObjectToAdd(duplicate=True)

    return _ObjectToAdd(contour=contour, source=source, model_key=model_key,
                        use_hierarchy=use_hierarchy)


async def handle_object_add(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle adding an object (manual drawing or model result) to the mask.

    ``objects`` (a list) adds several at once; see :func:`handle_objects_add`.
    """
    if isinstance(client_msg.data, dict) and "objects" in client_msg.data:
        await handle_objects_add(websocket, client_msg, state)
        return
    prepared = await _prepare_object_add(client_msg.data, state)
    if prepared.error:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id, type=ServerMessageType.ERROR, success=False,
            message=prepared.error, data=None,
        ))
        return
    if prepared.duplicate:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS,
            success=True,
            message="Object was skipped because it duplicates an existing object.",
            data={"skipped": True, "duplicate": True},
        ))
        return

    # Persist via the shared helper, exactly like the AI add flow: it inserts the
    # contour into the DB first (which assigns the real integer id and computes
    # its SVG path) and then broadcasts the single new object.
    #
    # The previous implementation broadcast the id-less session hierarchy *before*
    # the DB insert, which made the client invent a bogus (decimal) id for the new
    # object and rebuild from the full hierarchy — blanking every other object's
    # label until the next page reload.
    await add_object(prepared.contour, websocket, client_msg, state, source=prepared.source,
                     model_key=prepared.model_key, use_hierarchy=prepared.use_hierarchy)


async def handle_objects_add(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Add several objects in one request.

    ``objects`` lists them in the single-object form; every other field of the request
    (``source``, ``model_key``, ``added_by``, ``use_hierarchy``) applies to each object
    that does not set it itself. They are checked and saved one after another, as one
    request each would be - a later object is fitted around the earlier ones, and one
    that duplicates an earlier one is skipped - but they share one hierarchy instead of
    rebuilding it from the database three times per object, they are undone in one
    step, and the client gets one reply. One request per object made adding a few
    hundred outlines take minutes.

    The reply is one OBJECT_ADDED carrying the mask's whole hierarchy (the client
    replaces its object list in one update) and ``results``: per object, in request
    order, ``{"contour_id": id}``, ``{"skipped": true}`` (``"duplicate": true`` when an
    existing object already covers it) or ``{"error": message}``.
    """
    data = client_msg.data or {}
    items = data.get("objects")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        await send_msg(websocket, ServerMessage(
            id=client_msg.id, type=ServerMessageType.ERROR, success=False,
            message="objects must be a list of objects.", data=None,
        ))
        return
    shared = {key: value for key, value in data.items() if key != "objects"}
    group_id = history_db.new_group_id() if len(items) > 1 else None

    results: list[dict] = []
    with get_context_session() as db:
        label_hierarchy = await masks_db.load_label_hierarchy_of_mask(state.mask_id, db)
        hierarchy = None
        for item in items:
            if hierarchy is None:
                hierarchy = await masks_db.get_contour_hierarchy_of_mask(state.mask_id, db)
            try:
                prepared = await _prepare_object_add({**shared, **item}, state, hierarchy=hierarchy)
                if prepared.error:
                    results.append({"error": prepared.error})
                    continue
                if prepared.duplicate:
                    results.append({"skipped": True, "duplicate": True})
                    continue
                saved = await _save_object(
                    prepared.contour, state, db, group_id=group_id, source=prepared.source,
                    model_key=prepared.model_key, use_hierarchy=prepared.use_hierarchy,
                    hierarchy=hierarchy, label_hierarchy=label_hierarchy,
                )
            except Exception as exc:
                # One bad object must not cost the others; the ones saved before it are
                # committed already, and this one is rolled back whole (_save_object
                # commits once at its end). The shared hierarchy may hold half of it.
                logger.exception("Could not add object %d of %d to mask %s.",
                                 len(results) + 1, len(items), state.mask_id)
                db.rollback()
                hierarchy = None
                results.append({"error": str(exc) or type(exc).__name__})
                continue
            if not prepared.use_hierarchy:
                # Saved outside the hierarchy, so the shared one does not know it.
                hierarchy = None
            results.append({"skipped": True} if saved is None else {"contour_id": saved.id})
        hierarchy, payload = await masks_db.get_cached_contour_hierarchy_of_mask(state.mask_id, db)
    state.contour_hierarchy = hierarchy

    added = sum(1 for result in results if "contour_id" in result)
    skipped = sum(1 for result in results if result.get("skipped"))
    failed = sum(1 for result in results if "error" in result)
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECT_ADDED,
        success=True,
        message=f"Added {added} of {len(items)} objects.",
        data={
            **payload,
            "results": results,
            "added_count": added,
            "skipped_count": skipped,
            "failed_count": failed,
        },
    ))


async def handle_object_finalise(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Turn a temporary object into a non temporary one. For example: Temporary objects are added by AI models, if you
        make them non temporary, they will be added to the mask and can be used for training.
    """
    contour_id = client_msg.data.get("contour_id")
    with get_context_session() as db:
        # This used to call get_current_user() outside FastAPI's dependency
        # injection, which handed it Depends() sentinels instead of a token and a
        # session. Resolve the session's user directly instead.
        user = session_user(state, db)
        if user is None or not user.has_permission(state.dataset_id, Permission.REVIEW_APPROVE):
            await _deny(websocket, client_msg, Permission.REVIEW_APPROVE)
            return
        try:
            reviewed = await contours_db.review_contour(contour_id, user=user, db=db, strict=True)
            message = "Object finalised." if reviewed else "Object could not be finalised."
        except (PermissionError, KeyError) as exc:
            reviewed, message = False, str(exc)
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECT_MODIFIED if reviewed else ServerMessageType.ERROR,
        message=message,
        success=reviewed,
        data={
            "contour_id": contour_id,
            "reviewed_by": state.user_id,
        }
    ))


async def handle_object_delete(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle removing one object, or several at once, from the mask.

    Takes ``contour_ids`` (a list) or the single ``contour_id``. Several objects are
    deleted in one transaction and undone as one step, and the client gets one
    OBJECT_REMOVED for all of them - a per-object request each with its own commit
    made discarding many suggestions very slow.
    """
    data = client_msg.data or {}
    requested = data.get("contour_ids")
    if requested is None:
        requested = [data.get("contour_id")]
    contour_ids = list(dict.fromkeys(int(cid) for cid in requested if cid is not None))
    with get_context_session() as db:
        # Snapshot first: the delete cascades to the descendants, so once it has
        # run there is nothing left to describe what undo would have to bring back.
        # A child selected along with its parent is inside the parent's snapshot.
        root_ids = contours_db.top_level_contour_ids(contour_ids, db)
        snapshots = [history_db.snapshot_subtree(cid, db) for cid in root_ids]
        await contours_db.delete_contours(root_ids, db)
        group_id = history_db.new_group_id() if len(snapshots) > 1 else None
        for snapshot in snapshots:
            history_db.record_delete(db, state.mask_id, state.user_id, snapshot, group_id=group_id)
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECT_REMOVED,
        success=True,
        message=f"{len(contour_ids)} object(s) removed from mask." if len(contour_ids) > 1
        else "Object removed from mask.",
        data={"deleted_contours": contour_ids},
    ))


async def handle_object_modify(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle Modifying an object. Supports updating label_id and reviewed_by via WebSocket.
        label_id changes are validated against the dataset's label hierarchy.
    """
    contour_id = client_msg.data.get("contour_id")
    fields_to_be_updated = dict(client_msg.data.get("fields_to_be_updated") or {})

    # `reviewed_by` is never taken from the client: accepting it let a client mark
    # a contour as reviewed by arbitrary users. Approvals go through
    # review_contour(), which enforces the dataset's review policy.
    wants_review = bool(fields_to_be_updated.pop("reviewed_by", None))
    fields_to_be_updated.pop("author_username", None)
    assigns_label = "label_id" in fields_to_be_updated

    with get_context_session() as db:
        user = session_user(state, db)
        if user is None or not user.has_permission(state.dataset_id, Permission.ANNOTATION_EDIT_OWN):
            await _deny(websocket, client_msg, Permission.ANNOTATION_EDIT_OWN)
            return

        existing = db.query(Contours).filter_by(id=contour_id).first()
        authored_by_someone_else = (existing is not None
                                    and existing.author_username not in (None, state.user_id))
        if authored_by_someone_else and not user.has_permission(state.dataset_id,
                                                                Permission.ANNOTATION_EDIT_ANY):
            await _deny(websocket, client_msg, Permission.ANNOTATION_EDIT_ANY)
            return

        # Read the label before the update so the history knows what to go back to.
        previous_label_id = existing.label_id if existing is not None else None

        if fields_to_be_updated:
            await contours_db.modify_contour(contour_id, db=db, **fields_to_be_updated)
            if assigns_label:
                history_db.record_label_change(db, state.mask_id, state.user_id, contour_id,
                                               previous_label_id,
                                               fields_to_be_updated["label_id"])

        # An explicit approval goes through the review policy. Assigning a label
        # counts as one only for a reviewer labelling someone else's object; the
        # author labelling their own work has not reviewed it.
        if wants_review and user.has_permission(state.dataset_id, Permission.REVIEW_APPROVE):
            await contours_db.review_contour(contour_id, user=user, db=db, strict=False)
        elif assigns_label:
            await contours_db.approve_on_label_change(contour_id, user, state.dataset_id, db)

    if fields_to_be_updated or wants_review:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.OBJECT_MODIFIED,
            message="Modified object",
            success=True,
            data={
                "contour_id": contour_id,
                "fields_to_be_updated": fields_to_be_updated,
            },
        ))


async def handle_prompted_select_model(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle the selection of a prompted model. """
    selected_model = client_msg.data.get("selected_model")
    response = await state._running_backends[Backends.PROMPTED_SEGMENTATION.value].select_model(state.user_id,
                                                                                                selected_model)
    # The generic `ws.message` event only says a model was chosen; usage stats need which one.
    emit_ai("ai.model.select", username=state.user_id, session_id=state.activity_session,
            dataset_id=state.dataset_id, image_id=state.image_id,
            payload={"tool": "prompted", "model": selected_model, "ok": bool(response["success"])})
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.SUCCESS if response["success"] else ServerMessageType.ERROR,
        success=response["success"],
        message=response["message"],
        data=None
    ))


async def handle_prompted_segmentation(
        websocket: WebSocket,
        client_msg: ClientMessage,
        state: AnnotationSessionState,
        override_suggestion_disable=False,
):
    """ Handle prompted_segmentation using a prompted model. """
    model_identifier = client_msg.data.get("model_key")
    prompts_data = client_msg.data.get("prompts")
    prompts_model = Prompts.model_validate(prompts_data)
    using_refinement = state.refinement_contour_id is not None
    if await _tool_switched_off(websocket, client_msg, state,
                                AiTool.REFINE if using_refinement else AiTool.PROMPTED):
        return
    if using_refinement:
        # Get the contour to refine
        with get_context_session() as db:
            contour_model = await contours_db.get_contour(contour_id=state.refinement_contour_id, db=db)
        # The height and width are hardcoded here, which is not the preferred solution
        # It should resize to the og image shape, but for now this works.
        # SAM accepts previous masks in this format anyway.
        previous_mask = contour_model.to_binary_mask_model(250, 250)
        logger.debug(f"Using contour {state.refinement_contour_id} as previous mask for refinement.")
    else:
        previous_mask = None

    # Nested segmentation is currently ignored!

    # When annotating inside a focussed object (e.g. patches inside a football), the model
    # may return the parent itself as a candidate. Pass the focussed contour so the
    # operation can discard candidates that just re-segment it.
    focus_contour = None
    if state.focussed_contour_id is not None and state.contour_hierarchy is not None:
        focus_contour = state.contour_hierarchy.id_to_contour.get(state.focussed_contour_id)

    client_data = client_msg.data or {}
    inputs_data = client_data.get("inputs") or {}
    parameters = inputs_data.get("parameters") if isinstance(inputs_data, dict) else None
    if not parameters and isinstance(client_data.get("parameters"), dict):
        parameters = client_data.get("parameters")

    result = await run_prompted_segmentation(
        service=state._running_backends[Backends.PROMPTED_SEGMENTATION.value],
        image_url=state.image_db.file_path,
        image_width=state.image_db.width,
        image_height=state.image_db.height,
        model_key=model_identifier,
        prompts=prompts_model,
        user_id=state.user_id,
        session_id=getattr(state, "activity_session", None),
        previous_mask=previous_mask,
        parent_id=state.focussed_contour_id,
        focus_contour=focus_contour,
        parameters=parameters,
    )
    contour_model = result.contour

    if contour_model is None:
        # Every candidate duplicated the focussed object -> nothing new to add.
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS,
            success=True,
            message="No new object added: all candidates duplicated the focussed object.",
            data={"candidate_count": len(result.candidates)},
        ))
        return

    if using_refinement:
        # Make sure the label stays after refinement
        old_contour = state.contour_hierarchy.id_to_contour[state.refinement_contour_id]
        if old_contour.label_id is not None:
            contour_model.label_id = old_contour.label_id

        # The session's hierarchy is not patched here. It came from the shared read-through
        # cache, so writing into it would change what other readers of this mask see - and
        # it patched only one of the hierarchy's three indexes anyway, leaving root_contours
        # and the parent's children list pointing at the replaced contour. Replacing the
        # contour invalidates the cache entry, so the next read rebuilds it in full.
        if await replace_object(state.refinement_contour_id, contour_model, websocket, client_msg, state):
            with get_context_session() as db:
                provenance.record_refinement(db, state.refinement_contour_id,
                                             model_key=model_identifier, username=state.user_id)
    else:
        await add_object(contour_model, websocket, client_msg, state,
                         source=SuggestionSource.PROMPTED, model_key=model_identifier)


async def handle_suggestion_select_model(websocket: WebSocket, client_msg: ClientMessage,
                                         state: AnnotationSessionState):
    """ Handle the selection of a suggestion model. """
    if Backends.SUGGESTION_SEGMENTATION.value in state._running_backends:
        model_identifier = client_msg.data.get("model_identifier")
        response = await state._running_backends[Backends.SUGGESTION_SEGMENTATION.value].select_model(state.user_id,
                                                                                           model_identifier)
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS if response["success"] else ServerMessageType.ERROR,
            success=response["success"],
            message=response["message"],
            data=None
        ))
    else:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="Failed to enable annotation suggestion. Backend is not running.",
            data=None
        ))


async def handle_suggestion_enable(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle enabling of suggestion model. Leads to a state change. """
    if Backends.SUGGESTION_SEGMENTATION.value in state._running_backends:
        state._running_backends[Backends.SUGGESTION_SEGMENTATION.value].enable()
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS,
            success=True,
            message="Enabled annotation suggestion",
            data=None
        ))
    else:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="Failed to enable annotation suggestion. Backend is not running.",
            data=None
        ))


async def handle_suggestion_disable(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle disabling of suggestion model. Leads to a state change. """
    if Backends.SUGGESTION_SEGMENTATION.value in state._running_backends:
        state._running_backends[Backends.SUGGESTION_SEGMENTATION.value].disable()
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS,
            success=True,
            message="Disabled annotation suggestion",
            data=None
        ))
    else:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="Failed to disable annotation suggestion. Backend is not running.",
            data=None
        ))


async def handle_suggestion(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle the suggestion of a suggestion model. """
    if await _tool_switched_off(websocket, client_msg, state, AiTool.INSTANCE_SUGGESTION):
        return
    client_data = client_msg.data or {}
    seed_contour_ids = client_data.get("seed_contour_ids") or []
    inputs_data = client_data.get("inputs") or {}
    parameters = inputs_data.get("parameters") if isinstance(inputs_data, dict) else None
    if not parameters and isinstance(client_data.get("parameters"), dict):
        parameters = client_data.get("parameters")

    # Respect user-configured exemplar count (conditioning.count) if present
    conditioning = inputs_data.get("conditioning") if isinstance(inputs_data, dict) else {}
    count = conditioning.get("count") if isinstance(conditioning, dict) else None
    if count is not None and isinstance(count, int) and count > 0 and len(seed_contour_ids) > count:
        seed_contour_ids = seed_contour_ids[:count]

    with get_context_session() as db:
        contours = await contours_db.get_contours(seed_contour_ids, db)
    if count is not None and isinstance(count, int) and count > 0 and len(contours) > count:
        contours = contours[:count]

    height, width = state.image_db.height, state.image_db.width
    positive_exemplars = [contour.to_binary_mask_model(height, width) for contour in contours]

    # Find out the concept
    contour_labels = {contour.label_id for contour in contours if
                      contour.label_id is not None}  # Creates a set of contours
    label_id = contour_labels.pop() if len(
        contour_labels) == 1 else None  # If only one label is present we take it as a concept, otherwise we ignore it
    if label_id is not None:
        with get_context_session() as db:
            concept = await labels_db.get_label(label_id, db)
    else:
        concept = None

    with get_context_session() as db:
        hierarchy = await masks_db.get_contour_hierarchy_of_mask(state.mask_id, db)
        label_hierarchy = await labels_db.get_label_hierarchy(state.image_db.dataset_id, db)

    result = await run_suggestion_segmentation(
        service=state._running_backends[Backends.SUGGESTION_SEGMENTATION.value],
        image_url=state.image_db.file_path,
        model_key=client_data.get('model_key'),
        user_id=state.user_id,
        session_id=getattr(state, "activity_session", None),
        positive_exemplars=positive_exemplars,
        concept=concept,
        parent_regions=parent_region_masks(hierarchy, label_hierarchy, label_id, height, width),
        parameters=parameters,
    )

    # Instance suggestion may re-detect the seed exemplars themselves; drop those.
    suggested = filter_exemplar_overlaps(result.contours, contours)

    # Place the suggested instances in the hierarchy: tag them with the concept label and
    # nest each one under the existing contour (of the correct parent label) that contains
    # it. Contours without a valid parent stay at root level.
    suggested = assign_hierarchy_parents(suggested, hierarchy, label_hierarchy, label_id)

    # One suggestion run is one thing the user did, so it is one undo step however
    # many instances came back.
    group_id = history_db.new_group_id()
    persisted_contours = []
    with get_context_session() as db:
        for contour in suggested:
            suggestion_reparented: list[dict] = []
            persisted = await masks_db.add_contour_to_mask(
                mask_id=state.mask_id,
                contour_to_add=contour,
                db=db,
                author_username=state.user_id,
                reparented_info=suggestion_reparented,
            )
            if persisted is not None:
                history_db.record_create(db, state.mask_id, state.user_id, persisted.id,
                                         group_id=group_id, adopted_children=suggestion_reparented)
                persisted_contours.append((contour, persisted))
            else:
                logger.info(
                    "Skipped contour on mask %s because hierarchy fitting removed all pixels.",
                    state.mask_id,
                )
        provenance.record_suggestions(
            db, [persisted.id for _, persisted in persisted_contours],
            source=SuggestionSource.INSTANCE_SUGGESTION, model_key=client_data.get("model_key"),
            username=state.user_id, run_id=group_id,
        )

    # 1. Send SUCCESS acknowledgment first so the client's pending request resolves with accurate added_count
    await send_msg(websocket, ServerMessage(
        success=result.success,
        id=client_msg.id,
        type=ServerMessageType.SUCCESS,
        message=result.message,
        data={"added_count": len(persisted_contours)},
    ))

    # 2. Emit OBJECT_ADDED events for all persisted contours
    for original_contour, persisted in persisted_contours:
        await send_msg(websocket, ServerMessage(
            id=str(uuid4()),
            type=ServerMessageType.OBJECT_ADDED,
            success=True,
            message=f"Successfully added object with confidence score {original_contour.confidence:.1%}",
            data=persisted,
        ))
        for child_id in getattr(persisted, "_reparented_ids", []):
            await send_msg(websocket, ServerMessage(
                id=str(uuid4()),
                type=ServerMessageType.OBJECT_MODIFIED,
                success=True,
                message="Reparented object under new parent",
                data={
                    "contour_id": child_id,
                    "fields_to_be_updated": {
                        "parent_id": persisted.id,
                    },
                },
            ))


async def handle_instance_select_model(websocket: WebSocket, client_msg: ClientMessage,
                                       state: AnnotationSessionState):
    """ Handle the selection of an instance segmentation model. """
    if Backends.INSTANCE_SEGMENTATION.value in state._running_backends:
        selected_model = client_msg.data.get("selected_model")
        response = await state._running_backends[Backends.INSTANCE_SEGMENTATION.value].select_model(state.user_id,
                                                                                                   selected_model)
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS if response["success"] else ServerMessageType.ERROR,
            success=response["success"],
            message=response["message"],
            data=None
        ))
    else:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="Failed to select instance segmentation model. Backend is not running.",
            data=None
        ))


async def handle_instance_segmentation(websocket: WebSocket, client_msg: ClientMessage,
                                       state: AnnotationSessionState):
    """ Handle instance segmentation inference.

        ``override`` re-segments the whole image and replaces every contour currently on
        the mask. ``patch`` keeps existing contours and adds only non-overlapping model
        predictions. Omitted ``write_mode`` remains the destructive override behavior.
    """
    message_data = client_msg.data or {}
    write_mode = message_data.get("write_mode", "override")
    if write_mode not in {"patch", "override"}:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="write_mode must be either 'patch' or 'override'.",
            data=None,
        ))
        return

    if Backends.INSTANCE_SEGMENTATION.value not in state._running_backends:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.ERROR,
            success=False,
            message="Failed to run instance segmentation. Backend is not running.",
            data=None
        ))
        return
    if await _tool_switched_off(websocket, client_msg, state, AiTool.INSTANCE_SEGMENTATION):
        return

    model_registry_key = message_data.get("model_registry_key")
    inputs_data = message_data.get("inputs") or {}
    parameters = inputs_data.get("parameters") if isinstance(inputs_data, dict) else None
    if not parameters and isinstance(message_data.get("parameters"), dict):
        parameters = message_data.get("parameters")

    result = await run_instance_segmentation(
        service=state._running_backends[Backends.INSTANCE_SEGMENTATION.value],
        image_url=state.image_db.file_path,
        image_width=state.image_db.width,
        image_height=state.image_db.height,
        model_registry_key=model_registry_key,
        user_id=state.user_id,
        parameters=parameters,
        session_id=getattr(state, "activity_session", None),
    )

    suppressed_count = 0
    with get_context_session() as db:
        # A model with a fixed label space names its classes; label them in this dataset's
        # terms (mapped, discarded, or left unlabelled) before anything is written.
        contours_to_add = model_label_mapping.apply_mapping(
            db, getattr(state.image_db, "dataset_id", None) or getattr(state, "dataset_id", None),
            model_registry_key, result.contours,
        )
        result.contours = contours_to_add
        if write_mode == "patch":
            existing_hierarchy = await masks_db.get_contour_hierarchy_of_mask(state.mask_id, db)
            existing_contours = list(existing_hierarchy.id_to_contour.values())
            nms_result = nms(result.contours, existing=existing_contours)
            contours_to_add = [result.contours[index] for index in nms_result.kept]
            suppressed_count = len(nms_result.suppressed)
        else:
            # Preserve the established destructive behavior for override and for
            # clients that omit write_mode.
            await masks_db.delete_all_contours_of_mask(state.mask_id, db=db)

        added_ids = []
        for contour in contours_to_add:
            added = await masks_db.add_contour_to_mask(
                state.mask_id,
                contour,
                db=db,
                # Instance models currently return a flat list. Patch writes must
                # preserve that geometry and must not infer a hierarchy.
                check_hierarchy=write_mode == "override",
                author_username=state.user_id,
            )
            if added is not None:
                added_ids.extend(provenance.contour_ids_of(added))
        provenance.record_suggestions(
            db, added_ids, source=SuggestionSource.INSTANCE_SEGMENTATION,
            model_key=model_registry_key, username=state.user_id,
        )
        # Classes mapped to a label *and* an attribute value (species) set that value too.
        if any(getattr(contour, "model_class", None) for contour in contours_to_add):
            model_label_mapping.apply_class_attributes(
                db, getattr(state.image_db, "dataset_id", None) or getattr(state, "dataset_id", None),
                model_registry_key, added_ids,
            )
            db.commit()
        hierarchy, payload = await masks_db.get_cached_contour_hierarchy_of_mask(state.mask_id, db)
    state.contour_hierarchy = hierarchy

    # Send the full hierarchy so the client refreshes its object list in one go.
    # Use OBJECTS (not OBJECT_ADDED): the client resolves label names against the
    # dataset's label map on the OBJECTS path, so the detected instances keep their
    # labels. The matching message id also resolves the caller's pending request.
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECTS,
        success=result.success,
        message=result.message or f"Instance segmentation detected {len(contours_to_add)} objects.",
        data={
            **payload,
            "added_count": len(contours_to_add),
            "suppressed_count": suppressed_count,
        },
    ))


async def _save_object(object_to_add: Contour, state: AnnotationSessionState, db, *,
                       group_id: str | None, source: str, model_key: str | None,
                       use_hierarchy: bool, hierarchy=None, label_hierarchy=masks_db.NOT_LOADED,
                       reparented_ids: list[int] | None = None,
                       reparented_info: list[dict] | None = None):
    """Save one new object and log it: class attributes, provenance and undo history.

    ``hierarchy`` and ``label_hierarchy`` let a batch share what each add would
    otherwise load again (see ``masks_db.add_contour_to_mask``).

    Returns:
        The saved contour, or None when hierarchy fitting left nothing of it.
    """
    reparented_ids = [] if reparented_ids is None else reparented_ids
    reparented_info = [] if reparented_info is None else reparented_info
    response = await masks_db.add_contour_to_mask(
        mask_id=state.mask_id,
        contour_to_add=object_to_add,
        db=db,
        use_hierarchy=use_hierarchy,
        author_username=state.user_id,
        reparented_contour_ids=reparented_ids,
        reparented_info=reparented_info,
        hierarchy=hierarchy,
        label_hierarchy=label_hierarchy,
        commit=False,
    )
    if response is None:
        logger.info(
            "Skipped contour on mask %s because hierarchy fitting removed all pixels.",
            state.mask_id,
        )
        return None
    if getattr(object_to_add, "model_class", None) and model_key:
        dataset_id = getattr(getattr(state, "image_db", None), "dataset_id", None) or getattr(state, "dataset_id", None)
        if dataset_id is None and getattr(state, "image_id", None) is not None:
            try:
                dataset_id = dataset_id_for_image(state.image_id, db)
            except Exception:
                pass
        if dataset_id is None and getattr(state, "mask_id", None) is not None:
            try:
                mask_row = db.get(Masks, state.mask_id) if hasattr(db, "get") else db.query(Masks).get(state.mask_id)
                if mask_row is not None and mask_row.image_id is not None:
                    dataset_id = dataset_id_for_image(mask_row.image_id, db)
            except Exception:
                pass
        if dataset_id is not None:
            model_label_mapping.apply_class_attributes(
                db, dataset_id, model_key, provenance.contour_ids_of(response),
            )
    if source in provenance.AI_SOURCES:
        provenance.record_suggestions(db, provenance.contour_ids_of(response),
                                      source=source, model_key=model_key,
                                      username=state.user_id, run_id=group_id, commit=False)
    else:
        provenance.mark_manual(db, provenance.contour_ids_of(response), origin=source, commit=False)
    # Provenance swallows its own failures, but one that broke the session rolled
    # back the uncommitted contour with it: fail the object rather than report it saved.
    if db.get(Contours, response.id) is None:
        raise RuntimeError("Logging the object failed and undid saving it.")
    history_db.record_create(db, state.mask_id, state.user_id, response.id,
                             group_id=group_id, adopted_children=reparented_info, commit=False)
    # One commit for the object and everything logged about it, so an object whose
    # undo history fails is rolled back with it instead of staying un-undoable.
    db.commit()
    hierarchy_cache.invalidate(state.mask_id)
    return response


async def add_object(object_to_add: Contour, websocket: WebSocket, client_msg: ClientMessage,
                     state: AnnotationSessionState, group_id: str | None = None,
                     source: str = provenance.MANUAL, model_key: str | None = None,
                     use_hierarchy: bool = True):
    """Persist one new object and tell the client about it.

    Every interactive add reaches the database through here -- manual drawing,
    prompted segmentation and instance suggestion alike -- which makes it the one
    place the undo history has to be told about a creation. Instance segmentation
    is the exception, and deliberately so: it wipes and repopulates the mask
    through ``masks_db`` directly, and a per-object undo of half a replace-all
    would leave the mask in a state the user never saw.

    Args:
        group_id: Ties this creation to others made in the same operation, so a
            suggestion run that adds thirty objects is undone in one step.
        source: What created the object: ``provenance.MANUAL`` or an AI
            ``SuggestionSource``, which also logs the outline as a suggestion.
        model_key: The model behind an AI source.
    """
    reparented_ids: list[int] = []
    reparented_info: list[dict] = []
    with get_context_session() as db:
        response = await _save_object(object_to_add, state, db, group_id=group_id, source=source,
                                      model_key=model_key, use_hierarchy=use_hierarchy,
                                      reparented_ids=reparented_ids, reparented_info=reparented_info)
        if response is not None and getattr(state, "mask_id", None) is not None:
            try:
                state.contour_hierarchy = await masks_db.get_contour_hierarchy_of_mask(state.mask_id, db)
            except Exception:
                pass
    if response is None:
        await send_msg(websocket, ServerMessage(
            id=client_msg.id,
            type=ServerMessageType.SUCCESS,
            success=True,
            message="Object was skipped because it does not add any new pixels.",
            data={"skipped": True},
        ))
        return None
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECT_ADDED,
        success=True,
        message=f"Successfully added object with confidence score {object_to_add.confidence:.1%}",
        data=response.model_dump(mode="json") if hasattr(response, "model_dump") else response,
    ))
    for child_id in reparented_ids:
        await send_msg(websocket, ServerMessage(
            id=f"{client_msg.id}_reparent_{child_id}",
            type=ServerMessageType.OBJECT_MODIFIED,
            success=True,
            message="Reparented object under new parent",
            data={
                "contour_id": child_id,
                "fields_to_be_updated": {
                    "parent_id": response.id,
                },
            },
        ))
    return response


async def replace_object(old_object_id, new_object: Contour, websocket: WebSocket, client_msg: ClientMessage,
                         state: AnnotationSessionState):
    with get_context_session() as db:
        success = await contours_db.replace_contour(old_object_id, new_object, db,
                                                   author_username=state.user_id)
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.OBJECT_MODIFIED if success else ServerMessageType.ERROR,
        success=success,
        message="Successfully modified object." if success else f"Failed to replace contour {old_object_id}.",
        data=new_object.model_dump() if success else None,
    ))
    return success


async def handle_finish_annotation(websocket: WebSocket, client_msg: ClientMessage, state: AnnotationSessionState):
    """ Handle submitting a mask for review, i.e. marking it fully annotated. """
    with get_context_session() as db:
        user = session_user(state, db)
        if user is None or not user.has_permission(state.dataset_id, Permission.MASK_SUBMIT):
            await _deny(websocket, client_msg, Permission.MASK_SUBMIT)
            return
        # mark_mask_as_complete returns None; the old code subscripted it as a dict
        # and raised a TypeError on every finish.
        await masks_db.mark_mask_as_complete(state.mask_id, db, username=user.username)
        status = db.query(Masks).filter_by(id=state.mask_id).one().status
    await send_msg(websocket, ServerMessage(
        id=client_msg.id,
        type=ServerMessageType.SUCCESS,
        success=True,
        message="Mask submitted for review.",
        data={"mask_id": state.mask_id, "status": status},
    ))


async def handle_object_conflict_resolve(websocket: WebSocket, client_msg: ClientMessage,
                                         state: AnnotationSessionState):
    """ Handle how an object conflict should be resolved. """
    raise NotImplementedError("Method not implemented yet!")
