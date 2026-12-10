"""Ordering the data manager's object grid, with the review queue's sorting methods.

The methods are the ones registered for objects in ``app.services.queue_methods``
(hierarchy, confidence, uncertainty...), run through the same code as the review queue
(``queue_core.sort_units``: one method, or two taking turns, then optionally taking turns
over a metadata key). One more method exists only here: **by measurement**, any direct or
derived metric, built on the fly as the same kind of method so that it can take turns
with the others too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.contour_metrics import ContourMetrics
from app.database.contours import Contours
from app.database.images import Images
from app.database.masks import Masks
from app.exceptions import InvalidSceneGraphError
from app.schemas.queue import SortSettings
from app.services import queue_core
from app.services.queue_methods import METHODS, OBJECTS, MethodContext, QueueMethod

AS_LISTED = "as_listed"
MEASUREMENT = "measurement"


class ObjectSort(BaseModel):
    method: str = Field(AS_LISTED, description="'as_listed' (by image), 'measurement', or a review "
                                               "queue method for objects, e.g. 'confidence'.")
    direction: Literal["ascending", "descending"] | None = None
    round_robin_with: str | None = None
    balance_by: str | None = Field(None, description="Metadata key to take turns over.")
    metric: str | None = Field(None, description="For 'measurement': a metric or derived metric key.")
    component: int = Field(0, ge=0)


@dataclass
class _Unit:
    """An object as the review queue's methods see it."""
    key: int
    depth: int
    confidence: float


def options() -> list[dict]:
    """The sort choices for the grid, in the shape of the queue builders' options."""
    listed = {"key": AS_LISTED, "label": "By image", "directions": ["ascending"],
              "descriptions": {"ascending": "Objects of the same image together, in upload order."}}
    measured = {"key": MEASUREMENT, "label": "By measurement", "directions": ["descending", "ascending"],
                "descriptions": {"descending": "Largest values first.", "ascending": "Smallest values first."},
                "needs": ["metric"]}
    return [listed, measured, *(o.model_dump() for o in queue_core.method_options(OBJECTS))]


def _depths(db: Session, dataset_id: int) -> dict[int, int]:
    parent_of = dict(
        db.query(Contours.id, Contours.parent_id)
        .join(Masks, Masks.id == Contours.mask_id)
        .join(Images, Images.id == Masks.image_id)
        .filter(Images.dataset_id == dataset_id)
        .all()
    )
    depth_of: dict[int, int] = {}
    for start in parent_of:
        chain, current = [], start
        while current is not None and current not in depth_of and current in parent_of:
            chain.append(current)
            current = parent_of[current]
        base = depth_of.get(current, -1) if current is not None else -1
        for offset, node in enumerate(reversed(chain), start=1):
            depth_of[node] = base + offset
    return depth_of


def _measurement(db: Session, dataset_id: int, sort: ObjectSort, ids: list[int],
                 status: dict, exclude_not_fully_annotated: bool, exclude_unreviewed: bool) -> QueueMethod:
    """'By measurement' as a queue method: the metric's value per object, in display units."""
    from iquana_toolbox.quantification import METRIC_REGISTRY
    from app.services.database_access.datasets import _derived_metric_values, _pixel_to_physical_factor

    key = sort.metric
    if not key:
        raise InvalidSceneGraphError("Sorting by measurement needs a metric.")
    values: dict[int, float] = {}
    if key in METRIC_REGISTRY:
        rows = (
            db.query(ContourMetrics.contour_id, ContourMetrics.value, Images.scale_x, Images.scale_y)
            .join(Contours, Contours.id == ContourMetrics.contour_id)
            .join(Masks, Masks.id == Contours.mask_id)
            .join(Images, Images.id == Masks.image_id)
            .filter(ContourMetrics.contour_id.in_(ids), ContourMetrics.metric_key == key,
                    ContourMetrics.component == sort.component, ContourMetrics.stale == False)  # noqa: E712
        )
        for contour_id, value, sx, sy in rows:
            if value is None:
                continue
            factor = _pixel_to_physical_factor(key, sx or 1.0, sy or 1.0) if status["display_physical"] else 1.0
            values[contour_id] = value * factor
    else:
        everything, _, _, derived = _derived_metric_values(
            db, dataset_id, exclude_not_fully_annotated, exclude_unreviewed, status)
        if key not in {item.definition.key for item in everything if item.ok}:
            raise InvalidSceneGraphError(f"Unknown metric '{key}'.")
        series = derived.get(key)
        if series is not None:
            wanted = set(ids)
            values = {int(i): float(v) for i, v in series.dropna().items() if int(i) in wanted}
    return QueueMethod(MEASUREMENT, "By measurement",
                       {"descending": "Largest values first.", "ascending": "Smallest values first."},
                       lambda ctx: values, sorts=OBJECTS)


def sort_ids(db: Session, dataset_id: int, rows: list[tuple[int, int]], sort: ObjectSort, status: dict,
             exclude_not_fully_annotated: bool = False, exclude_unreviewed: bool = False) -> list[int]:
    """``rows`` (contour id, image id), already in image order, in the order ``sort`` asks for.

    Objects a method cannot score (no value of the measurement) follow the scored ones,
    in image order.
    """
    ids = [contour_id for contour_id, _ in rows]
    if sort.method == AS_LISTED and not sort.balance_by and not sort.round_robin_with:
        return ids

    def method(key: str) -> QueueMethod:
        if key == MEASUREMENT:
            return _measurement(db, dataset_id, sort, ids, status, exclude_not_fully_annotated,
                                exclude_unreviewed)
        if key == AS_LISTED:
            order = {i: n for n, i in enumerate(ids)}
            return QueueMethod(AS_LISTED, "By image", {"ascending": ""}, lambda ctx: order, sorts=OBJECTS)
        if key not in METHODS[OBJECTS]:
            raise InvalidSceneGraphError(
                f"Unknown sorting method '{key}'. Available: {', '.join(o['key'] for o in options())}.")
        return METHODS[OBJECTS][key]

    methods = [method(sort.method)]
    if sort.round_robin_with:
        methods.append(method(sort.round_robin_with))
    if sort.direction and sort.direction not in methods[0].directions:
        raise InvalidSceneGraphError(f"'{sort.method}' cannot sort {sort.direction}.")

    confidences = dict(db.query(Contours.id, Contours.confidence_score).filter(Contours.id.in_(ids)).all())
    depths = _depths(db, dataset_id)
    units = [_Unit(key=i, depth=depths.get(i, 0), confidence=float(confidences.get(i) or 1.0)) for i in ids]
    settings = SortSettings(method=sort.method, direction=sort.direction)
    ranked = queue_core.sort_units(methods, settings, MethodContext(db, units))
    if sort.balance_by:
        ranked = queue_core.balance(db, dataset_id, ranked, sort.balance_by, dict(rows))
    return [key for key, _, _ in ranked]
