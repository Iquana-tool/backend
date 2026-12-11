"""HTTP routes for the scene graph: given attributes and named relationships.

Everything sits under ``/scene-graph/dataset/{dataset_id}`` so the permission check
runs on the dataset in the path, and the service layer then refuses any id that
belongs to another dataset.

* Defining attributes and relationship names is curation: ``label.manage``.
* Setting values and drawing relationships follows the rules for editing a label:
  ``annotation.edit_own`` on your own objects, ``annotation.edit_any`` on anyone's.
* Reading needs ``annotation.read``.

Edits are REST rather than annotation-socket messages so that they work the same
from the annotation page, the dataset table and scripts. They still join the
annotator's undo history for the image(s) they touch.
"""
from contextlib import contextmanager
from logging import getLogger
from typing import Any

import io

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette import status

from app.database import get_session
from app.database.contours import Contours
from app.database.scene_graph import ObjectRelationships, SOURCE_USER, STATUS_CONFIRMED
from app.exceptions import InvalidSceneGraphError, SceneGraphNotFoundError
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import Permission
from app.services.database_access import annotation_history as history_db
from app.services.database_access import scene_graph as graph_db
from app.services.label_to_attribute import convert_labels_to_attribute
from app.services import llm, object_query_llm
from app.services.object_query import ObjectQuery, match_images, query_page, run_query
from app.services.object_query_llm import TranslateRequest, TranslateResponse
from app.services.object_sort import ObjectSort
from app.services import object_sort
from app.services.permissions import ensure_permission, require

router = APIRouter(prefix="/scene-graph", tags=["scene graph"])
logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class AttributeOption(BaseModel):
    value: str
    code: str | None = Field(default=None, description="External identifier, e.g. an AphiaID or IRI.")
    description: str | None = None


class AttributeCreate(BaseModel):
    name: str
    value_type: str = Field(default="categorical",
                            description="One of text | categorical | number | date | boolean.")
    unit: str | None = None
    options: list[AttributeOption | str] = Field(
        default_factory=list, description="Allowed values of a categorical attribute. Empty = open.")
    description: str | None = None
    label_ids: list[int] = Field(default_factory=list,
                                 description="Labels the attribute applies to. Empty = every label.")


class AttributeUpdate(BaseModel):
    name: str | None = None
    value_type: str | None = None
    unit: str | None = None
    options: list[AttributeOption | str] | None = None
    description: str | None = None
    label_ids: list[int] | None = None
    rename_options: dict[str, str] | None = Field(
        default=None, description="{old: new}: renames a value in the vocabulary and on every object.")


class AttributeValueSet(BaseModel):
    contour_ids: list[int] = Field(..., min_length=1)
    value: str | float | bool | None = Field(
        ..., description="The value; null means 'looked at, cannot tell'.")
    source: str = SOURCE_USER
    status: str = STATUS_CONFIRMED
    model_key: str | None = None
    confidence: float | None = None


class ContourSelection(BaseModel):
    contour_ids: list[int] = Field(..., min_length=1)


class RelationshipTypeCreate(BaseModel):
    name: str
    symmetric: bool = False
    description: str | None = None


class RelationshipTypeUpdate(BaseModel):
    name: str | None = None
    symmetric: bool | None = None
    description: str | None = None
    merge_into: int | None = Field(default=None,
                                   description="Fold this type into another one; other fields are ignored.")


class RelationshipCreate(BaseModel):
    subject_id: int
    object_ids: list[int] = Field(..., min_length=1)
    type_id: int | None = None
    type_name: str | None = Field(default=None, description="Picked up if the dataset uses it, created if not.")
    source: str = SOURCE_USER
    status: str = STATUS_CONFIRMED
    model_key: str | None = None
    confidence: float | None = None


class RelationshipSelection(BaseModel):
    relationship_ids: list[int] = Field(..., min_length=1)


class LabelsToAttributeRequest(BaseModel):
    label_ids: list[int] = Field(..., min_length=1, description="Sibling is-a labels, e.g. species.")
    attribute_name: str = Field(..., description="Categorical attribute that takes their names.")
    target_label_id: int | None = Field(default=None, description="An existing sibling label ...")
    target_label_name: str | None = Field(default=None, description="... or a new one's name.")
    dry_run: bool = Field(default=True, description="Report only. Send false to convert.")


class TransferRequest(BaseModel):
    from_ids: list[int] = Field(..., min_length=1)
    to_id: int
    move_relationships: bool = Field(
        default=False, description="True for a merge (edges follow), false for a split.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fail(exc: Exception):
    if isinstance(exc, SceneGraphNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


def _ensure_may_edit_objects(db: Session, dataset_id: int, contour_ids,
                             user: AuthenticatedUser) -> None:
    """Refuse when any object belongs to someone else and the caller may only edit their own."""
    if user.has_permission(dataset_id, Permission.ANNOTATION_EDIT_ANY):
        return
    others = [cid for (cid, author) in
              db.query(Contours.id, Contours.author_username)
              .filter(Contours.id.in_(list(contour_ids))).all()
              if author not in (None, user.username)]
    if others:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Object(s) {', '.join(map(str, sorted(others)[:10]))} were created by someone "
                   f"else and you may only edit your own.",
        )


@contextmanager
def _graph_errors(db: Session):
    """Turn the service's domain errors into HTTP errors, rolling the session back."""
    try:
        yield
    except (InvalidSceneGraphError, SceneGraphNotFoundError) as exc:
        db.rollback()
        _fail(exc)


# ---------------------------------------------------------------------------
# Attribute definitions
# ---------------------------------------------------------------------------

@router.get("/dataset/{dataset_id}/attributes")
async def list_attributes(
        dataset_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """Every attribute of the dataset, with its type, vocabulary and label scope."""
    return {"success": True,
            "attributes": [d.to_dict() for d in graph_db.list_attributes(db, dataset_id)]}


@router.post("/dataset/{dataset_id}/attributes", status_code=status.HTTP_201_CREATED)
async def create_attribute(
        dataset_id: int,
        body: AttributeCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    with _graph_errors(db):
        definition = graph_db.create_attribute(
            db, dataset_id, body.name, value_type=body.value_type, unit=body.unit,
            options=[o if isinstance(o, str) else o.model_dump() for o in body.options],
            description=body.description, label_ids=body.label_ids, username=user.username,
        )
    db.commit()
    return {"success": True, "attribute": definition.to_dict()}


@router.patch("/dataset/{dataset_id}/attributes/{attribute_id}")
async def update_attribute(
        dataset_id: int,
        attribute_id: int,
        body: AttributeUpdate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    """Rename, retype, change the vocabulary or scope. Stored values are re-validated,
    and the change is refused, naming the values that would not fit."""
    with _graph_errors(db):
        definition = graph_db.update_attribute(
            db, dataset_id, attribute_id, name=body.name, value_type=body.value_type,
            unit=body.unit,
            options=(None if body.options is None
                     else [o if isinstance(o, str) else o.model_dump() for o in body.options]),
            description=body.description, label_ids=body.label_ids,
            rename_options=body.rename_options,
        )
    db.commit()
    return {"success": True, "attribute": definition.to_dict()}


@router.delete("/dataset/{dataset_id}/attributes/{attribute_id}")
async def delete_attribute(
        dataset_id: int,
        attribute_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    """Delete an attribute and every value of it."""
    with _graph_errors(db):
        removed = graph_db.delete_attribute(db, dataset_id, attribute_id)
    db.commit()
    return {"success": True, "values_removed": removed}


# ---------------------------------------------------------------------------
# Attribute values
# ---------------------------------------------------------------------------

@router.post("/dataset/{dataset_id}/attributes/{attribute_id}/values")
async def set_attribute_values(
        dataset_id: int,
        attribute_id: int,
        body: AttributeValueSet,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Set one attribute to one value on one or many objects (one undo step)."""
    _ensure_may_edit_objects(db, dataset_id, body.contour_ids, user)
    with _graph_errors(db):
        changes = graph_db.set_attribute_values(
            db, dataset_id, attribute_id, body.contour_ids, body.value, username=user.username,
            source=body.source, status=body.status, model_key=body.model_key,
            confidence=body.confidence,
        )
    db.commit()
    history_db.record_attribute_changes(db, user.username, changes)
    return {"success": True, "changed": [c["contour_id"] for c in changes]}


@router.post("/dataset/{dataset_id}/attributes/{attribute_id}/values/clear")
async def clear_attribute_values(
        dataset_id: int,
        attribute_id: int,
        body: ContourSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Unset an attribute on objects (back to 'not annotated')."""
    _ensure_may_edit_objects(db, dataset_id, body.contour_ids, user)
    with _graph_errors(db):
        changes = graph_db.clear_attribute_values(db, dataset_id, attribute_id, body.contour_ids)
    db.commit()
    history_db.record_attribute_changes(db, user.username, changes)
    return {"success": True, "cleared": [c["contour_id"] for c in changes]}


@router.post("/dataset/{dataset_id}/attributes/{attribute_id}/values/confirm")
async def confirm_attribute_values(
        dataset_id: int,
        attribute_id: int,
        body: ContourSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Accept model-suggested values on objects."""
    _ensure_may_edit_objects(db, dataset_id, body.contour_ids, user)
    with _graph_errors(db):
        changes = graph_db.confirm_attribute_values(db, dataset_id, attribute_id,
                                                    body.contour_ids, user.username)
    db.commit()
    history_db.record_attribute_changes(db, user.username, changes)
    return {"success": True, "confirmed": [c["contour_id"] for c in changes]}


@router.post("/dataset/{dataset_id}/objects/attributes")
async def get_object_attributes(
        dataset_id: int,
        body: ContourSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """The given attributes of some objects, as ``{contour_id: [values]}``."""
    with _graph_errors(db):
        graph_db.contours_in_dataset(db, dataset_id, body.contour_ids)
    values = graph_db.attributes_of_contours(db, body.contour_ids)
    return {"success": True, "attributes": {str(cid): values.get(cid, []) for cid in body.contour_ids}}


# ---------------------------------------------------------------------------
# Relationship types
# ---------------------------------------------------------------------------

@router.get("/dataset/{dataset_id}/relationship-types")
async def list_relationship_types(
        dataset_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """Every relationship name of the dataset, with how often it is used (the canvas
    ranks its autocomplete by that)."""
    counts = graph_db.relationship_type_usage(db, dataset_id)
    return {"success": True,
            "relationship_types": [{**t.to_dict(), "usage_count": counts.get(t.id, 0)}
                                   for t in graph_db.list_relationship_types(db, dataset_id)]}


@router.post("/dataset/{dataset_id}/relationship-types", status_code=status.HTTP_201_CREATED)
async def create_relationship_type(
        dataset_id: int,
        body: RelationshipTypeCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    with _graph_errors(db):
        rel_type = graph_db.create_relationship_type(db, dataset_id, body.name, body.symmetric,
                                                     body.description, username=user.username)
    db.commit()
    return {"success": True, "relationship_type": rel_type.to_dict()}


@router.patch("/dataset/{dataset_id}/relationship-types/{type_id}")
async def update_relationship_type(
        dataset_id: int,
        type_id: int,
        body: RelationshipTypeUpdate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    """Rename, make (a)symmetric, or merge into another type."""
    with _graph_errors(db):
        if body.merge_into is not None:
            rel_type = graph_db.merge_relationship_types(db, dataset_id, type_id, body.merge_into)
        else:
            rel_type = graph_db.update_relationship_type(db, dataset_id, type_id, name=body.name,
                                                         symmetric=body.symmetric,
                                                         description=body.description)
    db.commit()
    return {"success": True, "relationship_type": rel_type.to_dict()}


@router.delete("/dataset/{dataset_id}/relationship-types/{type_id}")
async def delete_relationship_type(
        dataset_id: int,
        type_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    with _graph_errors(db):
        removed = graph_db.delete_relationship_type(db, dataset_id, type_id)
    db.commit()
    return {"success": True, "relationships_removed": removed}


# ---------------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------------

@router.post("/dataset/{dataset_id}/relationships")
async def add_relationships(
        dataset_id: int,
        body: RelationshipCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_CREATE)),
):
    """Relate one object to one or more others: ``subject <type> object`` for each."""
    with _graph_errors(db):
        edges, created = graph_db.add_relationships(
            db, dataset_id, body.subject_id, body.object_ids, type_id=body.type_id,
            type_name=body.type_name, username=user.username, source=body.source,
            status=body.status, model_key=body.model_key, confidence=body.confidence,
        )
        result = [graph_db.edge_to_dict(edge) for edge in edges]
    db.commit()
    history_db.record_relationship_changes(db, user.username, created=created, deleted=[])
    return {"success": True, "relationships": result,
            "created": [state["id"] for state in created]}


@router.post("/dataset/{dataset_id}/relationships/delete")
async def delete_relationships(
        dataset_id: int,
        body: RelationshipSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Delete relationships. Someone else's need ``annotation.edit_any``."""
    if not user.has_permission(dataset_id, Permission.ANNOTATION_EDIT_ANY):
        others = [rid for (rid, author) in
                  db.query(ObjectRelationships.id, ObjectRelationships.author_username)
                  .filter(ObjectRelationships.id.in_(body.relationship_ids)).all()
                  if author not in (None, user.username)]
        if others:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                                detail="Some of these relationships were drawn by someone else.")
    with _graph_errors(db):
        deleted = graph_db.delete_relationships(db, dataset_id, body.relationship_ids)
    db.commit()
    history_db.record_relationship_changes(db, user.username, created=[], deleted=deleted)
    return {"success": True, "deleted": [state["id"] for state in deleted]}


class GroupCreate(BaseModel):
    contour_ids: list[int] = Field(..., min_length=2, max_length=1000)
    extend: bool = Field(False, description="The first object starts a link: join the group of this "
                                            "type it is already in, if exactly one.")
    type_id: int | None = None
    type_name: str | None = None


class RelationshipRemoval(BaseModel):
    contour_ids: list[int] = Field(..., min_length=1, max_length=5000)
    type_id: int | None = None
    type_name: str | None = None


@router.post("/dataset/{dataset_id}/groups")
async def add_group(
        dataset_id: int,
        body: GroupCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_CREATE)),
):
    """Put two or more objects, on any images of the dataset, into one undirected group
    of a relationship type ("same_colony"). A group with exactly these members is reused.
    Its id is what the members share in the export (``<type>_group``)."""
    # Growing someone else's group edits it, which needs ``annotation.edit_any`` as
    # removing from it does; making a new group only needs ``annotation.create``.
    may_change_others = user.has_permission(dataset_id, Permission.ANNOTATION_EDIT_ANY)
    with _graph_errors(db):
        try:
            group, changes = graph_db.add_group(db, dataset_id, body.contour_ids, type_id=body.type_id,
                                                type_name=body.type_name, username=user.username,
                                                extend=body.extend, may_change_others=may_change_others)
        except PermissionError as exc:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
        result = graph_db.edge_to_dict(group)
    db.commit()
    # A grown group is recorded as replaced (old state deleted, new created), so undo
    # brings its old membership back.
    created, deleted = (changes[-1:], changes[:1]) if len(changes) == 2 else (changes, [])
    history_db.record_relationship_changes(db, user.username, created=created, deleted=deleted)
    return {"success": True, "group": result, "created": bool(changes)}


@router.post("/dataset/{dataset_id}/relationships/remove")
async def remove_from_relationships(
        dataset_id: int,
        body: RelationshipRemoval,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Take objects out of their relationships (of one type, if named): edges with one of
    them as an end go, groups lose them (and go once fewer than two members are left).
    Changing someone else's relationships needs ``annotation.edit_any``."""
    with _graph_errors(db):
        if not user.has_permission(dataset_id, Permission.ANNOTATION_EDIT_ANY):
            graph_db.contours_in_dataset(db, dataset_id, body.contour_ids)
            authors = {rel.author_username for rel in graph_db.relationships_of_contours(db, body.contour_ids)}
            if authors - {None, user.username}:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                                    detail="Some of these relationships were made by someone else.")
        deleted, changed = graph_db.remove_from_relationships(
            db, dataset_id, body.contour_ids, type_id=body.type_id, type_name=body.type_name)
        after = [graph_db.edge_state(db.get(ObjectRelationships, state["id"])) for state in changed]
    db.commit()
    # A group that lost members is recorded as replaced: undo brings the old membership back.
    history_db.record_relationship_changes(db, user.username, created=after, deleted=[*deleted, *changed])
    return {"success": True, "deleted": [state["id"] for state in deleted],
            "changed": [state["id"] for state in changed]}


@router.post("/dataset/{dataset_id}/relationships/confirm")
async def confirm_relationships(
        dataset_id: int,
        body: RelationshipSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Accept model-suggested relationships."""
    with _graph_errors(db):
        edges = graph_db.confirm_relationships(db, dataset_id, body.relationship_ids, user.username)
        result = [graph_db.edge_to_dict(edge) for edge in edges]
    db.commit()
    return {"success": True, "relationships": result}


@router.post("/dataset/{dataset_id}/objects/transfer")
async def transfer_graph(
        dataset_id: int,
        body: TransferRequest,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_EDIT_OWN)),
):
    """Carry attributes (and, for a merge, relationships) over to another object.

    Call it for a split (from the original to the new half) and before deleting the
    absorbed objects of a merge (from them to the survivor, ``move_relationships``).
    """
    _ensure_may_edit_objects(db, dataset_id, [*body.from_ids, body.to_id], user)
    with _graph_errors(db):
        result = graph_db.transfer(db, dataset_id, body.from_ids, body.to_id,
                                   body.move_relationships)
    db.commit()
    return {"success": True, **result}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

@router.get("/image/{image_id}")
async def get_image_scene_graph(
        image_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ, "image_id")),
) -> dict[str, Any]:
    """One image as a scene graph: scene metadata, objects with their attributes and
    metrics, and every relationship (part-of and named)."""
    with _graph_errors(db):
        graph = graph_db.image_scene_graph(db, image_id)
    return {"success": True, **graph}


@router.post("/dataset/{dataset_id}/objects/query")
async def query_objects(
        dataset_id: int,
        body: ObjectQuery,
        format: str = "json",
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """Find objects by label, given attributes, image metadata, measured metrics and
    relationships.

    Returns one row per object: image, label, parent, ``meta_*`` (image metadata),
    ``attr_*`` (given attributes), ``rel_*`` (relationships) and the requested
    metrics, in the same units as the quantification page. Metric thresholds are read
    in that unit too; ``scale_status`` says which it is (the ``X-Iquana-Unit`` header
    for CSV). ``format=csv`` downloads the table (needs ``export.quantification``).
    """
    if format not in ("json", "csv"):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="format must be 'json' or 'csv'.")
    if format == "csv":
        ensure_permission(user, dataset_id, Permission.EXPORT_QUANTIFICATION)
    with _graph_errors(db):
        df = run_query(db, dataset_id, body)
    if format == "csv":
        buffer = io.StringIO()
        df.drop(columns=[c for c in ("coords_x", "coords_y") if c in df.columns]).to_csv(
            buffer, index=False)
        return StreamingResponse(
            iter([buffer.getvalue()]), media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="objects_dataset_{dataset_id}.csv"',
                     "X-Iquana-Unit": df.attrs["scale_status"]["display_unit"]},
        )
    return {"success": True, "count": len(df), "scale_status": df.attrs["scale_status"],
            "columns": list(df.columns),
            "rows": df.astype(object).where(df.notna(), None).to_dict(orient="records")}


class ObjectPageRequest(BaseModel):
    query: ObjectQuery = Field(default_factory=ObjectQuery)
    sort: ObjectSort = Field(default_factory=ObjectSort)
    include_index: bool = Field(False, description="Also return every match (id, label, image, "
                                                    "mask) in grid order, e.g. to select them all.")
    limit: int = Field(default=60, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


@router.get("/dataset/{dataset_id}/objects/sort-options")
async def object_sort_options(
        dataset_id: int,
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """How the object grid can be ordered: by image, by a measurement, or by the review
    queue's methods for objects (hierarchy, confidence, uncertainty...)."""
    return {"success": True, "options": object_sort.options()}


@router.post("/dataset/{dataset_id}/objects/page")
async def query_objects_page(
        dataset_id: int,
        body: ObjectPageRequest,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """One page of the objects matching a query, for the data manager's object grid.

    ``total`` counts every match; ``label_counts`` counts the matches per label as if the
    query named no label, so each label chip can say what choosing it would show. Each
    item carries its image, bounding box (image pixels), a ``crop_version`` for the crop
    URL (``/contours/{id}/crop?v=``) and its values from the export table (metrics in
    ``units``, ``attr_*``, ``meta_*``, ``rel_*``, derived metrics).
    """
    with _graph_errors(db):
        page = query_page(db, dataset_id, body.query, body.limit, body.offset, body.sort,
                          include_index=body.include_index)
    return {"success": True, **page}


class ObjectCropsRequest(BaseModel):
    ids: list[int] = Field(..., max_length=500)
    size: int = Field(default=256, ge=32, le=768)
    pad: float = Field(default=0.15, ge=0.0, le=2.0)
    colors: dict[int, str] = Field(default_factory=dict,
                                   description="Outline colour per object id; default: the label's.")
    children: bool = True


@router.post("/dataset/{dataset_id}/images/match")
async def match_images_route(
        dataset_id: int,
        body: ObjectQuery,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """The ids of the images an object query selects, for the data manager's image grid.

    Image conditions (metadata, workflow status) select images directly; object
    conditions select the images holding at least one matching object. With labels in
    the query, the images holding a matching object of those labels. Also the objects
    per label (``label_counts``), for the label chips.
    """
    with _graph_errors(db):
        result = match_images(db, dataset_id, body)
    return {"success": True, **result}


@router.post("/dataset/{dataset_id}/objects/crops")
async def stream_object_crops(
        dataset_id: int,
        body: ObjectCropsRequest,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """The crops of many objects as one streamed response, each sent as soon as it exists.

    Newline-delimited JSON, one line per object in the order they finish:
    ``{"id", "src": "data:image/webp;base64,..."}`` or ``{"id", "error"}``. For a grid this
    beats one request per crop: one access check, two queries for all of them, rendering
    in parallel on the server, and no browser limit of six requests at a time. Objects of
    other datasets come back as errors. Single crops: ``GET /contours/{id}/crop``.
    """
    import base64
    import json

    from app.services import object_crops

    try:
        colours = {cid: object_crops.normalise_colour(c) for cid, c in body.colors.items()}
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    ids = list(dict.fromkeys(body.ids))
    jobs = object_crops.plan_crops(db, ids, size=body.size, pad=body.pad, colours=colours,
                                   children=body.children, dataset_id=dataset_id)
    db.close()  # Rendering needs no database; do not hold a connection while streaming.

    def lines():
        for missing in (cid for cid in ids if cid not in jobs):
            yield json.dumps({"id": missing, "error": "No such object in this dataset."}) + "\n"
        for job, result in object_crops.render_many(list(jobs.values())):
            if isinstance(result, Exception):
                yield json.dumps({"id": job.contour_id, "error": str(result)}) + "\n"
            else:
                data = base64.b64encode(result.read_bytes()).decode("ascii")
                yield json.dumps({"id": job.contour_id, "src": f"data:image/webp;base64,{data}"}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


@router.post("/dataset/{dataset_id}/objects/translate", response_model=TranslateResponse)
def translate_object_query(
        dataset_id: int,
        body: TranslateRequest,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """A sentence ("coral fragments of species X with at least 50 polyps") as an object
    query, with a one-line paraphrase and notes on what it could not express.

    Nothing is run: the caller shows the query as editable filters and runs it with
    ``/objects/page``. The LLM sees the dataset's vocabulary (label, attribute, metadata,
    metric and relationship names, some values), never an image. 403 when the dataset
    has LLM assistants switched off. Plain ``def``: the LLM call blocks.
    """
    config = llm.resolve(user, db, dataset_id)
    return object_query_llm.translate(config, db, user.username, dataset_id, body)


@router.post("/dataset/{dataset_id}/labels/convert-to-attribute")
async def labels_to_attribute(
        dataset_id: int,
        body: LabelsToAttributeRequest,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.LABEL_MANAGE)),
):
    """Fold is-a labels (``Acropora``, ``Pocillopora``) into one label (``Coral
    fragment``) and an attribute value each (``species``).

    Objects keep their ids, outlines, children and reviews. A dry run (the default)
    reports what would change: objects relabelled, values written, objects whose
    existing value disagrees, child labels, model mappings and profiles re-pointed.
    """
    with _graph_errors(db):
        report = convert_labels_to_attribute(
            db, dataset_id, body.label_ids, body.attribute_name,
            target_label_id=body.target_label_id, target_label_name=body.target_label_name,
            dry_run=body.dry_run, username=user.username,
        )
    if body.dry_run:
        db.rollback()
    else:
        db.commit()
    return {"success": True, **report.to_dict()}
