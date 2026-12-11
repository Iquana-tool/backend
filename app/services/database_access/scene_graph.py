"""Reading and writing the scene graph: attribute definitions and values, relationship
types and relationships.

See ``app.database.scene_graph`` for the model. Everything here is dataset-scoped:
callers pass the dataset they checked permissions on, and every id they hand in is
verified to belong to it, so a route cannot be used to reach another dataset's
objects by guessing ids.

Write functions do not commit unless they say so; the caller owns the transaction
(the routes commit once, after recording the undo history).
"""
from __future__ import annotations

from collections import defaultdict
from logging import getLogger

from sqlalchemy import and_, func
from sqlalchemy.orm import Session, aliased

from app.database.contours import Contours
from app.database.images import Images
from app.database.labels import Labels
from app.database.masks import Masks
from app.database.scene_graph import (
    SOURCE_USER,
    SOURCES,
    STATUS_CONFIRMED,
    STATUSES,
    ObjectAttributeDefinitions,
    ObjectAttributes,
    ROLE_OBJECT,
    ROLE_SUBJECT,
    ObjectRelationships,
    RelationshipMembers,
    RelationshipTypes,
)
from app.exceptions import (
    InvalidMetadataError,
    InvalidSceneGraphError,
    SceneGraphNotFoundError,
)
from app.services.database_access.image_metadata import normalize_key, normalize_value
from app.services.metadata_types import MetadataValueType, coerce

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _name(raw: str) -> str:
    """Canonical attribute / relationship name, by the metadata-key rules."""
    try:
        return normalize_key(raw)
    except InvalidMetadataError as exc:
        raise InvalidSceneGraphError(str(exc).replace("metadata key", "name")) from exc


def contours_in_dataset(db: Session, dataset_id: int, contour_ids) -> dict[int, Contours]:
    """``{id: contour}`` for the given ids, all of which must belong to ``dataset_id``.

    :raises SceneGraphNotFoundError: naming the ids that are missing or elsewhere.
    """
    wanted = {int(cid) for cid in contour_ids}
    if not wanted:
        return {}
    rows = (
        db.query(Contours)
        .join(Masks, Masks.id == Contours.mask_id)
        .join(Images, Images.id == Masks.image_id)
        .filter(Contours.id.in_(wanted), Images.dataset_id == dataset_id)
        .all()
    )
    found = {row.id: row for row in rows}
    missing = sorted(wanted - found.keys())
    if missing:
        raise SceneGraphNotFoundError(
            f"Object(s) {', '.join(map(str, missing[:10]))} do not exist in dataset {dataset_id}."
        )
    return found


def _check_provenance(source: str, status: str) -> None:
    if source not in SOURCES:
        raise InvalidSceneGraphError(f"source must be one of {', '.join(SOURCES)}.")
    if status not in STATUSES:
        raise InvalidSceneGraphError(f"status must be one of {', '.join(STATUSES)}.")


# ---------------------------------------------------------------------------
# Attribute definitions
# ---------------------------------------------------------------------------

def _normalize_options(options) -> list[dict]:
    """Accept ``["Acropora", ...]`` or ``[{"value": ..., "code": ...}, ...]``.

    Values are trimmed and must be unique; ``code`` and ``description`` are optional.
    """
    normalized: list[dict] = []
    seen: set[str] = set()
    for option in options or []:
        if isinstance(option, str):
            option = {"value": option}
        if not isinstance(option, dict) or "value" not in option:
            raise InvalidSceneGraphError("Each option needs a 'value'.")
        value = normalize_value(option["value"])
        if not value:
            raise InvalidSceneGraphError("An option cannot be empty.")
        if value in seen:
            raise InvalidSceneGraphError(f"Option '{value}' is listed twice.")
        seen.add(value)
        normalized.append({
            "value": value,
            "code": (str(option["code"]).strip() or None) if option.get("code") else None,
            "description": (str(option["description"]).strip() or None)
            if option.get("description") else None,
        })
    return normalized


def _value_type(raw) -> MetadataValueType:
    try:
        return MetadataValueType(raw)
    except ValueError:
        raise InvalidSceneGraphError(
            f"value_type must be one of {', '.join(t.value for t in MetadataValueType)}."
        )


def _labels_in_dataset(db: Session, dataset_id: int, label_ids) -> list[Labels]:
    wanted = {int(lid) for lid in label_ids or []}
    if not wanted:
        return []
    labels = db.query(Labels).filter(Labels.id.in_(wanted), Labels.dataset_id == dataset_id).all()
    missing = wanted - {label.id for label in labels}
    if missing:
        raise SceneGraphNotFoundError(
            f"Label(s) {', '.join(map(str, sorted(missing)))} do not exist in dataset {dataset_id}."
        )
    return labels


def list_attributes(db: Session, dataset_id: int) -> list[ObjectAttributeDefinitions]:
    return (db.query(ObjectAttributeDefinitions)
            .filter_by(dataset_id=dataset_id)
            .order_by(ObjectAttributeDefinitions.name)
            .all())


def get_attribute(db: Session, dataset_id: int, attribute_id: int) -> ObjectAttributeDefinitions:
    definition = (db.query(ObjectAttributeDefinitions)
                  .filter_by(id=attribute_id, dataset_id=dataset_id)
                  .first())
    if definition is None:
        raise SceneGraphNotFoundError(f"Dataset {dataset_id} has no attribute {attribute_id}.")
    return definition


def find_attribute(db: Session, dataset_id: int, name: str) -> ObjectAttributeDefinitions | None:
    return (db.query(ObjectAttributeDefinitions)
            .filter_by(dataset_id=dataset_id, name=_name(name))
            .first())


def create_attribute(
        db: Session,
        dataset_id: int,
        name: str,
        value_type: str = MetadataValueType.CATEGORICAL.value,
        unit: str | None = None,
        options=None,
        description: str | None = None,
        label_ids=None,
        username: str | None = None,
) -> ObjectAttributeDefinitions:
    """Define a new attribute. Names are unique per dataset."""
    name = _name(name)
    if find_attribute(db, dataset_id, name) is not None:
        raise InvalidSceneGraphError(f"Attribute '{name}' already exists in this dataset.")
    definition = ObjectAttributeDefinitions(
        dataset_id=dataset_id,
        name=name,
        value_type=_value_type(value_type).value,
        unit=(unit or None),
        options=_normalize_options(options),
        description=(description or None),
        created_by=username,
    )
    definition.labels = _labels_in_dataset(db, dataset_id, label_ids)
    db.add(definition)
    db.flush()
    return definition


def update_attribute(
        db: Session,
        dataset_id: int,
        attribute_id: int,
        name: str | None = None,
        value_type: str | None = None,
        unit: str | None = None,
        options=None,
        description: str | None = None,
        label_ids=None,
        rename_options: dict[str, str] | None = None,
) -> ObjectAttributeDefinitions:
    """Change an attribute's declaration, re-validating every stored value.

    As for image-metadata keys, retyping or narrowing the vocabulary is refused,
    naming the offending values, when stored values would not fit. ``rename_options``
    (``{old: new}``) renames values in the vocabulary *and* on every object in one go,
    which is how a split like ``Acropora`` / ``acropora`` is repaired.

    ``None`` leaves a field as it is; an empty string clears ``unit``/``description``,
    an empty list clears ``options``/``label_ids``.
    """
    definition = get_attribute(db, dataset_id, attribute_id)

    if name is not None:
        new_name = _name(name)
        clash = find_attribute(db, dataset_id, new_name)
        if clash is not None and clash.id != definition.id:
            raise InvalidSceneGraphError(f"Attribute '{new_name}' already exists in this dataset.")
        definition.name = new_name

    new_type = _value_type(value_type) if value_type else MetadataValueType(definition.value_type)
    new_options = (_normalize_options(options) if options is not None
                   else [dict(option) for option in definition.options or []])

    renames = {normalize_value(old): normalize_value(new)
               for old, new in (rename_options or {}).items()}
    if any(not new for new in renames.values()):
        raise InvalidSceneGraphError("An option cannot be renamed to an empty value.")
    if renames and options is None:
        # Rename in the vocabulary too, unless the caller sent a new one.
        for option in new_options:
            if option["value"] in renames:
                option["value"] = renames[option["value"]]
        if len({o["value"] for o in new_options}) != len(new_options):
            raise InvalidSceneGraphError("Renaming would list an option twice.")

    allowed = [option["value"] for option in new_options]
    rows = (db.query(ObjectAttributes)
            .filter(ObjectAttributes.attribute_id == definition.id,
                    ObjectAttributes.value.is_not(None))
            .all())
    coerced, rejected = [], []
    for row in rows:
        value = renames.get(row.value, row.value)
        try:
            canonical, numeric = coerce(value, new_type, allowed)
        except InvalidMetadataError:
            rejected.append(value)
            continue
        coerced.append((row, canonical, numeric))
    if rejected:
        sample = sorted(set(rejected))[:5]
        raise InvalidSceneGraphError(
            f"{len(rejected)} object(s) have a '{definition.name}' value that is not a valid "
            f"{new_type.value}: {', '.join(repr(v) for v in sample)}"
            + (" ..." if len(set(rejected)) > len(sample) else "")
            + ". Fix or clear those values first."
        )
    for row, canonical, numeric in coerced:
        row.value = canonical
        row.value_num = numeric

    definition.value_type = new_type.value
    definition.options = new_options
    if unit is not None:
        definition.unit = unit or None
    if description is not None:
        definition.description = description or None
    if label_ids is not None:
        definition.labels = _labels_in_dataset(db, dataset_id, label_ids)
    db.flush()
    return definition


def delete_attribute(db: Session, dataset_id: int, attribute_id: int) -> int:
    """Delete an attribute and every value of it. Returns how many values went."""
    definition = get_attribute(db, dataset_id, attribute_id)
    count = db.query(ObjectAttributes).filter_by(attribute_id=definition.id).count()
    db.delete(definition)
    db.flush()
    return count


# ---------------------------------------------------------------------------
# Attribute values
# ---------------------------------------------------------------------------

def value_row_state(row: ObjectAttributes | None) -> dict | None:
    """A value row as plain data, for the undo history. ``None`` = no row."""
    if row is None:
        return None
    return {
        "value": row.value,
        "value_num": row.value_num,
        "source": row.source,
        "status": row.status,
        "model_key": row.model_key,
        "confidence": row.confidence,
        "author_username": row.author_username,
    }


def apply_value_state(db: Session, contour_id: int, attribute_id: int, state: dict | None) -> None:
    """Make the (object, attribute) row match ``state`` exactly; ``None`` deletes it."""
    row = db.query(ObjectAttributes).filter_by(contour_id=contour_id,
                                               attribute_id=attribute_id).first()
    if state is None:
        if row is not None:
            db.delete(row)
        return
    if row is None:
        row = ObjectAttributes(contour_id=contour_id, attribute_id=attribute_id)
        db.add(row)
    for key, value in state.items():
        setattr(row, key, value)


def coerce_value(definition: ObjectAttributeDefinitions, value) -> tuple[str | None, float | None]:
    """Validate one value against its attribute. ``None`` (cannot tell) passes as is."""
    if value is None:
        return None, None
    if isinstance(value, bool):
        value = "true" if value else "false"
    text = normalize_value(value)
    if not text:
        raise InvalidSceneGraphError(
            "An empty value is not a value. Clear the attribute to unset it, or send null "
            "for 'cannot tell'."
        )
    try:
        return coerce(text, definition.value_type, definition.option_values)
    except InvalidMetadataError as exc:
        message = str(exc)
        if definition.option_values and definition.value_type == MetadataValueType.CATEGORICAL:
            message = (f"'{text}' is not an allowed value of '{definition.name}'. Allowed: "
                       f"{', '.join(definition.option_values[:10])}"
                       + (" ..." if len(definition.option_values) > 10 else "") + ".")
        raise InvalidSceneGraphError(message) from exc


def set_attribute_values(
        db: Session,
        dataset_id: int,
        attribute_id: int,
        contour_ids,
        value,
        username: str | None = None,
        source: str = SOURCE_USER,
        status: str = STATUS_CONFIRMED,
        model_key: str | None = None,
        confidence: float | None = None,
) -> list[dict]:
    """Set one attribute to one value on many objects.

    ``value`` is a string (or number/bool, stringified), or ``None`` for *cannot tell*.
    Objects whose label is outside the attribute's scope are refused, naming them.

    Returns the changes as ``[{contour_id, mask_id, attribute_id, before, after}]``
    for the undo history; objects whose value did not change are left out.
    """
    _check_provenance(source, status)
    definition = get_attribute(db, dataset_id, attribute_id)
    contours = contours_in_dataset(db, dataset_id, contour_ids)
    out_of_scope = sorted(cid for cid, c in contours.items() if not definition.applies_to(c.label_id))
    if out_of_scope:
        raise InvalidSceneGraphError(
            f"'{definition.name}' does not apply to the label of object(s) "
            f"{', '.join(map(str, out_of_scope[:10]))}."
        )
    canonical, numeric = coerce_value(definition, value)

    existing = {
        row.contour_id: row
        for row in db.query(ObjectAttributes).filter(
            ObjectAttributes.attribute_id == definition.id,
            ObjectAttributes.contour_id.in_(contours.keys()),
        )
    }
    after = {
        "value": canonical,
        "value_num": numeric,
        "source": source,
        "status": status,
        "model_key": model_key,
        "confidence": confidence,
        "author_username": username,
    }
    changes = []
    for contour_id in sorted(contours):
        before = value_row_state(existing.get(contour_id))
        if before is not None and all(before[k] == after[k]
                                      for k in ("value", "source", "status", "model_key")):
            continue
        apply_value_state(db, contour_id, definition.id, after)
        changes.append({"contour_id": contour_id, "mask_id": contours[contour_id].mask_id,
                        "attribute_id": definition.id, "before": before, "after": dict(after)})
    db.flush()
    return changes


def clear_attribute_values(db: Session, dataset_id: int, attribute_id: int, contour_ids) -> list[dict]:
    """Unset one attribute on many objects (back to *not annotated*)."""
    definition = get_attribute(db, dataset_id, attribute_id)
    contours = contours_in_dataset(db, dataset_id, contour_ids)
    rows = db.query(ObjectAttributes).filter(
        ObjectAttributes.attribute_id == definition.id,
        ObjectAttributes.contour_id.in_(contours.keys()),
    ).all()
    changes = []
    for row in rows:
        changes.append({"contour_id": row.contour_id, "mask_id": contours[row.contour_id].mask_id,
                        "attribute_id": definition.id, "before": value_row_state(row),
                        "after": None})
        db.delete(row)
    db.flush()
    return changes


def confirm_attribute_values(db: Session, dataset_id: int, attribute_id: int, contour_ids,
                             username: str | None) -> list[dict]:
    """Accept suggested values: they become confirmed, credited to ``username``."""
    definition = get_attribute(db, dataset_id, attribute_id)
    contours = contours_in_dataset(db, dataset_id, contour_ids)
    changes = []
    for row in db.query(ObjectAttributes).filter(
            ObjectAttributes.attribute_id == definition.id,
            ObjectAttributes.contour_id.in_(contours.keys()),
            ObjectAttributes.status != STATUS_CONFIRMED):
        before = value_row_state(row)
        row.status = STATUS_CONFIRMED
        row.author_username = username
        changes.append({"contour_id": row.contour_id, "mask_id": contours[row.contour_id].mask_id,
                        "attribute_id": definition.id, "before": before,
                        "after": value_row_state(row)})
    db.flush()
    return changes


def attributes_of_contours(db: Session, contour_ids) -> dict[int, list[dict]]:
    """``{contour_id: [value dict, ...]}``, each with its definition's name and scope."""
    ids = list(contour_ids)
    out: dict[int, list[dict]] = defaultdict(list)
    if not ids:
        return out
    rows = (db.query(ObjectAttributes, Contours.label_id)
            .join(Contours, Contours.id == ObjectAttributes.contour_id)
            .filter(ObjectAttributes.contour_id.in_(ids))
            .all())
    for row, label_id in rows:
        definition = row.definition
        out[row.contour_id].append({
            "attribute_id": definition.id,
            "name": definition.name,
            "value": row.value,
            "unit": definition.unit,
            "cannot_tell": row.value is None,
            "source": row.source,
            "status": row.status,
            "model_key": row.model_key,
            "confidence": row.confidence,
            "author_username": row.author_username,
            # Kept when the object was relabelled out of the attribute's scope, so that
            # relabelling back restores it; exports skip it.
            "out_of_scope": not definition.applies_to(label_id),
        })
    return out


# ---------------------------------------------------------------------------
# Relationship types
# ---------------------------------------------------------------------------

def list_relationship_types(db: Session, dataset_id: int) -> list[RelationshipTypes]:
    return (db.query(RelationshipTypes)
            .filter_by(dataset_id=dataset_id)
            .order_by(RelationshipTypes.name)
            .all())


def relationship_type_usage(db: Session, dataset_id: int) -> dict[int, int]:
    """``{type_id: number of relationships}`` across the dataset (edges and groups)."""
    rows = (db.query(ObjectRelationships.type_id, func.count(ObjectRelationships.id))
            .filter(ObjectRelationships.dataset_id == dataset_id)
            .group_by(ObjectRelationships.type_id)
            .all())
    return {type_id: count for type_id, count in rows}


def get_relationship_type(db: Session, dataset_id: int, type_id: int) -> RelationshipTypes:
    rel_type = db.query(RelationshipTypes).filter_by(id=type_id, dataset_id=dataset_id).first()
    if rel_type is None:
        raise SceneGraphNotFoundError(f"Dataset {dataset_id} has no relationship type {type_id}.")
    return rel_type


def find_relationship_type(db: Session, dataset_id: int, name: str) -> RelationshipTypes | None:
    return db.query(RelationshipTypes).filter_by(dataset_id=dataset_id, name=_name(name)).first()


def create_relationship_type(db: Session, dataset_id: int, name: str, symmetric: bool = False,
                             description: str | None = None,
                             username: str | None = None) -> RelationshipTypes:
    name = _name(name)
    if find_relationship_type(db, dataset_id, name) is not None:
        raise InvalidSceneGraphError(f"Relationship '{name}' already exists in this dataset.")
    rel_type = RelationshipTypes(dataset_id=dataset_id, name=name, symmetric=bool(symmetric),
                                 description=description or None, created_by=username)
    db.add(rel_type)
    db.flush()
    return rel_type


def ensure_relationship_type(db: Session, dataset_id: int, name: str,
                             username: str | None = None) -> RelationshipTypes:
    """The type called ``name``, created (as directed) if the dataset does not use it yet.

    This is how names get reused: typing an existing name picks it up.
    """
    return (find_relationship_type(db, dataset_id, name)
            or create_relationship_type(db, dataset_id, name, username=username))


def _set_members(rel: ObjectRelationships, members: list[tuple[int, str | None]]) -> None:
    """Make ``rel``'s members exactly ``(contour_id, role)`` pairs, editing in place.

    The contour id is part of a member row's key, so a member that stays keeps its row
    (and only changes its role); rebuilding the list would delete and re-insert the same
    key in one flush.
    """
    wanted = dict(members)
    for member in list(rel.members):
        if member.contour_id not in wanted:
            rel.members.remove(member)
    have = {member.contour_id: member for member in rel.members}
    for contour_id, role in wanted.items():
        if contour_id in have:
            have[contour_id].role = role
        else:
            rel.members.append(RelationshipMembers(contour_id=contour_id, role=role))


def _set_ends(edge: ObjectRelationships, subject_id: int, object_id: int) -> None:
    _set_members(edge, [(subject_id, ROLE_SUBJECT), (object_id, ROLE_OBJECT)])


def _edges_of_type(db: Session, type_id: int) -> list[ObjectRelationships]:
    return [rel for rel in (db.query(ObjectRelationships).filter_by(type_id=type_id)
                            .order_by(ObjectRelationships.id)) if rel.is_edge]


def update_relationship_type(db: Session, dataset_id: int, type_id: int, name: str | None = None,
                             symmetric: bool | None = None,
                             description: str | None = None) -> RelationshipTypes:
    """Rename or redeclare a type.

    Making a type symmetric rewrites its edges into canonical order (lower id first)
    and drops the duplicates that creates (``A touches B`` and ``B touches A``). Groups
    have no direction and are left alone.
    """
    rel_type = get_relationship_type(db, dataset_id, type_id)
    if name is not None:
        new_name = _name(name)
        clash = find_relationship_type(db, dataset_id, new_name)
        if clash is not None and clash.id != rel_type.id:
            raise InvalidSceneGraphError(f"Relationship '{new_name}' already exists in this dataset.")
        rel_type.name = new_name
    if description is not None:
        rel_type.description = description or None
    if symmetric is not None and bool(symmetric) != bool(rel_type.symmetric):
        rel_type.symmetric = bool(symmetric)
        if rel_type.symmetric:
            seen: set[tuple[int, int]] = set()
            for edge in _edges_of_type(db, rel_type.id):
                pair = (min(edge.subject_id, edge.object_id), max(edge.subject_id, edge.object_id))
                if pair in seen:
                    db.delete(edge)
                    continue
                seen.add(pair)
                if edge.subject_id > edge.object_id:
                    _set_ends(edge, *pair)
    db.flush()
    return rel_type


def merge_relationship_types(db: Session, dataset_id: int, source_id: int,
                             target_id: int) -> RelationshipTypes:
    """Fold one relationship name into another ("attached to" into "attached_to")."""
    source = get_relationship_type(db, dataset_id, source_id)
    target = get_relationship_type(db, dataset_id, target_id)
    if source.id == target.id:
        return target
    existing = {(e.subject_id, e.object_id) for e in _edges_of_type(db, target.id)}
    for rel in db.query(ObjectRelationships).filter_by(type_id=source.id).all():
        rel.type_id = target.id
        if not rel.is_edge:
            continue
        pair = (rel.subject_id, rel.object_id)
        if target.symmetric:
            pair = (min(pair), max(pair))
        if pair in existing:
            db.delete(rel)
            continue
        existing.add(pair)
        if pair != (rel.subject_id, rel.object_id):
            _set_ends(rel, *pair)
    db.flush()
    db.delete(source)
    db.flush()
    return target


def delete_relationship_type(db: Session, dataset_id: int, type_id: int) -> int:
    """Delete a type and all its relationships. Returns how many went."""
    rel_type = get_relationship_type(db, dataset_id, type_id)
    count = db.query(ObjectRelationships).filter_by(type_id=rel_type.id).count()
    db.delete(rel_type)
    db.flush()
    return count


# ---------------------------------------------------------------------------
# Relationships: edges and groups
# ---------------------------------------------------------------------------

def edge_state(edge: ObjectRelationships) -> dict:
    """A relationship as plain data, for the undo history and snapshots.

    ``members`` is the whole truth; ``subject_id`` / ``object_id`` repeat an edge's ends
    (None for a group), which is the shape older history entries have.
    """
    return {
        "id": edge.id,
        "dataset_id": edge.dataset_id,
        "type_id": edge.type_id,
        "subject_id": edge.subject_id,
        "object_id": edge.object_id,
        "members": [{"contour_id": m.contour_id, "role": m.role} for m in edge.members],
        "source": edge.source,
        "status": edge.status,
        "model_key": edge.model_key,
        "confidence": edge.confidence,
        "author_username": edge.author_username,
        "created_at": edge.created_at.isoformat() if edge.created_at else None,
    }


def _state_members(state: dict) -> list[dict]:
    """The members of a stored state; older states only had the two ends."""
    if state.get("members"):
        return state["members"]
    return [{"contour_id": state["subject_id"], "role": ROLE_SUBJECT},
            {"contour_id": state["object_id"], "role": ROLE_OBJECT}]


def edge_to_dict(edge: ObjectRelationships) -> dict:
    """A relationship for API responses: its state plus the type's name and its shape."""
    return {**edge_state(edge), "type": edge.type.name, "symmetric": bool(edge.type.symmetric),
            "kind": "edge" if edge.is_edge else "group"}


def _find_edge(db: Session, type_id: int, subject_id: int, object_id: int,
               exclude_id: int | None = None) -> ObjectRelationships | None:
    subject = aliased(RelationshipMembers)
    obj = aliased(RelationshipMembers)
    sql = (db.query(ObjectRelationships)
           .join(subject, and_(subject.relationship_id == ObjectRelationships.id,
                               subject.contour_id == subject_id, subject.role == ROLE_SUBJECT))
           .join(obj, and_(obj.relationship_id == ObjectRelationships.id,
                           obj.contour_id == object_id, obj.role == ROLE_OBJECT))
           .filter(ObjectRelationships.type_id == type_id))
    if exclude_id is not None:
        sql = sql.filter(ObjectRelationships.id != exclude_id)
    return next((rel for rel in sql if rel.is_edge), None)


def _type_for(db: Session, dataset_id: int, type_id: int | None, type_name: str | None,
              username: str | None) -> RelationshipTypes:
    if (type_id is None) == (type_name is None):
        raise InvalidSceneGraphError("Name the relationship by exactly one of type_id or type_name.")
    return (get_relationship_type(db, dataset_id, type_id) if type_id is not None
            else ensure_relationship_type(db, dataset_id, type_name, username=username))


def add_relationships(
        db: Session,
        dataset_id: int,
        subject_id: int,
        object_ids,
        type_id: int | None = None,
        type_name: str | None = None,
        username: str | None = None,
        source: str = SOURCE_USER,
        status: str = STATUS_CONFIRMED,
        model_key: str | None = None,
        confidence: float | None = None,
) -> tuple[list[ObjectRelationships], list[dict]]:
    """Connect ``subject`` to each of ``object_ids`` with one edge each.

    Selecting several objects fans out from the subject: A→B, A→C. Edges that already
    exist are left alone. Name the type by id, or by name (created if new). The objects
    may lie on different images.

    Returns ``(edges, created_states)``: every requested edge (new or already there)
    and the states of the ones actually created, for the undo history.
    """
    _check_provenance(source, status)
    rel_type = _type_for(db, dataset_id, type_id, type_name, username)
    object_ids = [int(oid) for oid in object_ids]
    if not object_ids:
        raise InvalidSceneGraphError("A relationship needs at least one other object.")
    if int(subject_id) in object_ids:
        raise InvalidSceneGraphError("An object cannot be related to itself.")
    contours_in_dataset(db, dataset_id, [subject_id, *object_ids])

    edges, created = [], []
    for object_id in dict.fromkeys(object_ids):
        a, b = int(subject_id), object_id
        if rel_type.symmetric and a > b:
            a, b = b, a
        edge = _find_edge(db, rel_type.id, a, b)
        if edge is None:
            edge = ObjectRelationships(dataset_id=dataset_id, type_id=rel_type.id, source=source,
                                       status=status, model_key=model_key, confidence=confidence,
                                       author_username=username)
            _set_ends(edge, a, b)
            db.add(edge)
            db.flush()
            created.append(edge_state(edge))
        edges.append(edge)
    return edges, created


def add_group(
        db: Session,
        dataset_id: int,
        contour_ids,
        type_id: int | None = None,
        type_name: str | None = None,
        username: str | None = None,
        source: str = SOURCE_USER,
        status: str = STATUS_CONFIRMED,
        extend: bool = False,
        may_change_others: bool = True,
) -> tuple[ObjectRelationships, list[dict]]:
    """Put two or more objects into one undirected group ("the same colony").

    With ``extend`` the first object is the one a link starts from: when it is already
    in exactly one group of this type, the others join that group instead of forming a
    new one ("same as" grows one group rather than a chain of pairs). The undo history
    then gets the group's old state as deleted and its new one as created.

    The objects may lie on any images of the dataset. A group of the same type with
    exactly these members is reused rather than doubled.

    Growing a group changes it, so without ``may_change_others`` a group someone else
    made is not grown: :class:`PermissionError`, before anything changes.

    Returns ``(group, created_states)`` for the undo history.
    """
    _check_provenance(source, status)
    ids = list(dict.fromkeys(int(cid) for cid in contour_ids))
    if len(ids) < 2:
        raise InvalidSceneGraphError("A group needs at least two objects.")
    rel_type = _type_for(db, dataset_id, type_id, type_name, username)
    contours_in_dataset(db, dataset_id, ids)
    if extend:
        mine = [rel for rel in relationships_of_contours(db, [ids[0]])
                if rel.type_id == rel_type.id and rel.is_group]
        if len(mine) == 1:
            group = mine[0]
            before = edge_state(group)
            new = [cid for cid in ids if cid not in group.member_ids]
            if not new:
                return group, []
            if not may_change_others and group.author_username not in (None, username):
                raise PermissionError("This group was made by someone else.")
            _set_members(group, [(m.contour_id, None) for m in group.members] + [(cid, None) for cid in new])
            db.flush()
            return group, [before, edge_state(group)]
    wanted = sorted(ids)
    member = aliased(RelationshipMembers)
    candidates = (db.query(ObjectRelationships)
                  .join(member, member.relationship_id == ObjectRelationships.id)
                  .filter(ObjectRelationships.type_id == rel_type.id, member.contour_id == wanted[0])
                  .all())
    for rel in candidates:
        if rel.is_group and sorted(rel.member_ids) == wanted:
            return rel, []
    group = ObjectRelationships(dataset_id=dataset_id, type_id=rel_type.id, source=source,
                                status=status, author_username=username)
    group.members = [RelationshipMembers(contour_id=cid, role=None) for cid in wanted]
    db.add(group)
    db.flush()
    return group, [edge_state(group)]


def remove_from_relationships(db: Session, dataset_id: int, contour_ids, type_id: int | None = None,
                              type_name: str | None = None) -> tuple[list[dict], list[dict]]:
    """Take objects out of every relationship (of one type, if given) they are part of.

    An edge with one of them as an end goes; a group loses them and goes too once
    fewer than two members are left.

    Returns ``(deleted_states, changed_before_states)``: the relationships removed, and
    the groups as they were before they lost members, for the undo history.
    """
    ids = {int(cid) for cid in contour_ids}
    contours_in_dataset(db, dataset_id, ids)
    type_filter = None
    if type_id is not None or type_name is not None:
        type_filter = _type_for(db, dataset_id, type_id, type_name, None).id
    deleted, changed = [], []
    for rel in relationships_of_contours(db, ids):
        if type_filter is not None and rel.type_id != type_filter:
            continue
        before = edge_state(rel)
        keep = [m for m in rel.members if m.contour_id not in ids]
        if rel.is_edge or len(keep) < 2:
            deleted.append(before)
            db.delete(rel)
        else:
            _set_members(rel, [(m.contour_id, m.role) for m in keep])
            changed.append(before)
    db.flush()
    return deleted, changed


def get_relationship(db: Session, dataset_id: int, relationship_id: int) -> ObjectRelationships:
    edge = db.query(ObjectRelationships).filter_by(id=relationship_id, dataset_id=dataset_id).first()
    if edge is None:
        raise SceneGraphNotFoundError(f"Dataset {dataset_id} has no relationship {relationship_id}.")
    return edge


def delete_relationships(db: Session, dataset_id: int, relationship_ids) -> list[dict]:
    """Delete relationships by id. Returns their states for the undo history."""
    deleted = []
    for relationship_id in relationship_ids:
        edge = get_relationship(db, dataset_id, int(relationship_id))
        deleted.append(edge_state(edge))
        db.delete(edge)
    db.flush()
    return deleted


def confirm_relationships(db: Session, dataset_id: int, relationship_ids,
                          username: str | None) -> list[ObjectRelationships]:
    """Accept suggested relationships."""
    edges = [get_relationship(db, dataset_id, int(rid)) for rid in relationship_ids]
    for edge in edges:
        if edge.status != STATUS_CONFIRMED:
            edge.status = STATUS_CONFIRMED
            edge.author_username = username
    db.flush()
    return edges


def restore_edge(db: Session, state: dict) -> bool:
    """Bring a relationship back as it was in ``state``, under its original id.

    If the row is still there (its objects were deleted, which removes only their
    member rows), the missing members are put back. False when it cannot come back:
    its type is gone, fewer than two of its objects exist, or an edge between the same
    ends now exists under another id.
    """
    if db.query(RelationshipTypes.id).filter_by(id=state["type_id"]).first() is None:
        return False
    members = _state_members(state)
    ids = [m["contour_id"] for m in members]
    alive = {cid for (cid,) in db.query(Contours.id).filter(Contours.id.in_(ids))}
    members = [m for m in members if m["contour_id"] in alive]
    is_edge = any(m["role"] for m in _state_members(state))
    if len(members) < 2 or (is_edge and len(members) != 2):
        return False
    existing = db.get(ObjectRelationships, state["id"])
    if existing is not None:
        have = set(existing.member_ids)
        for m in members:
            if m["contour_id"] not in have:
                existing.members.append(RelationshipMembers(contour_id=m["contour_id"], role=m["role"]))
        db.flush()
        return True
    if is_edge:
        ends = {m["role"]: m["contour_id"] for m in members}
        if _find_edge(db, state["type_id"], ends.get(ROLE_SUBJECT), ends.get(ROLE_OBJECT)) is not None:
            return False
    from datetime import datetime
    fields = {k: v for k, v in state.items() if k not in ("members", "subject_id", "object_id")}
    fields["created_at"] = (datetime.fromisoformat(state["created_at"])
                            if state.get("created_at") else None)
    rel = ObjectRelationships(**fields)
    rel.members = [RelationshipMembers(contour_id=m["contour_id"], role=m["role"]) for m in members]
    db.add(rel)
    db.flush()
    return True


def relationships_of_contours(db: Session, contour_ids) -> list[ObjectRelationships]:
    """Every complete relationship (edge with both ends, group of two or more) with at
    least one member among ``contour_ids``."""
    ids = list(contour_ids)
    if not ids:
        return []
    member = aliased(RelationshipMembers)
    rows = (db.query(ObjectRelationships)
            .join(member, member.relationship_id == ObjectRelationships.id)
            .filter(member.contour_id.in_(ids))
            .order_by(ObjectRelationships.id)
            .distinct()
            .all())
    return [rel for rel in rows if rel.complete]


# ---------------------------------------------------------------------------
# Moving graph data between objects (split and merge)
# ---------------------------------------------------------------------------

def transfer(db: Session, dataset_id: int, from_ids, to_id: int,
             move_relationships: bool) -> dict:
    """Carry attributes (and optionally relationships) from some objects to another.

    For the two outline operations that create or remove objects:

    * **split** keeps the original and adds a new half: transfer from the original to
      the new half, without moving relationships, so the half gets the same species
      and the relationships stay where they were drawn;
    * **merge** keeps the largest object and deletes the rest: transfer from the
      absorbed objects to the survivor *with* relationships, before deleting them.

    Attributes the target already has are kept; missing ones are filled from the
    sources in the order given. Moved edges that would become self-loops or
    duplicates are dropped; a group keeps the survivor once.
    """
    from_ids = [int(fid) for fid in from_ids if int(fid) != int(to_id)]
    contours_in_dataset(db, dataset_id, [*from_ids, to_id])
    target = db.get(Contours, int(to_id))

    have = {row.attribute_id for row in db.query(ObjectAttributes).filter_by(contour_id=to_id)}
    copied = 0
    for from_id in from_ids:
        for row in db.query(ObjectAttributes).filter_by(contour_id=from_id).order_by(ObjectAttributes.id):
            if row.attribute_id in have or not row.definition.applies_to(target.label_id):
                continue
            state = value_row_state(row)
            apply_value_state(db, to_id, row.attribute_id, state)
            have.add(row.attribute_id)
            copied += 1

    moved = dropped = 0
    if move_relationships and from_ids:
        absorbed = set(from_ids)
        for rel in relationships_of_contours(db, from_ids):
            if rel.is_edge:
                subject = to_id if rel.subject_id in absorbed else rel.subject_id
                obj = to_id if rel.object_id in absorbed else rel.object_id
                if rel.type.symmetric and subject > obj:
                    subject, obj = obj, subject
                if subject == obj or _find_edge(db, rel.type_id, subject, obj, exclude_id=rel.id):
                    db.delete(rel)
                    dropped += 1
                    continue
                _set_ends(rel, subject, obj)
            else:
                members = list(dict.fromkeys(to_id if cid in absorbed else cid for cid in rel.member_ids))
                if len(members) < 2:
                    db.delete(rel)
                    dropped += 1
                    continue
                _set_members(rel, [(cid, None) for cid in members])
            moved += 1
    db.flush()
    return {"attributes_copied": copied, "relationships_moved": moved,
            "relationships_dropped": dropped}


# ---------------------------------------------------------------------------
# Tables for export and grouping
# ---------------------------------------------------------------------------

#: How a confirmed "looked at, cannot tell" value is written into exports and group
#: names. Distinct from an empty cell, which means nobody set the attribute.
CANNOT_TELL = "(cannot tell)"

#: Prefix that marks a quantification ``group_by`` as an object attribute rather than
#: an image-metadata key: ``group_by=attr:species``.
ATTRIBUTE_GROUP_PREFIX = "attr:"

#: Attribute types that can be a grouping axis, as for metadata keys.
_GROUPABLE_ATTRIBUTE_TYPES = {MetadataValueType.CATEGORICAL.value, MetadataValueType.BOOLEAN.value}


def assert_groupable_attribute(db: Session, dataset_id: int, name: str) -> str:
    """Check that an attribute can split a quantification, returning its name.

    :raises InvalidSceneGraphError: if it does not exist or has too many distinct values.
    """
    definition = find_attribute(db, dataset_id, name)
    if definition is None:
        raise InvalidSceneGraphError(f"This dataset has no attribute '{name}'.")
    if definition.value_type not in _GROUPABLE_ATTRIBUTE_TYPES:
        raise InvalidSceneGraphError(
            f"'{definition.name}' is a {definition.value_type} attribute, which has too many "
            f"distinct values to group by. Group by a category or yes/no attribute instead."
        )
    return definition.name


def attribute_columns(db: Session, dataset_id: int,
                      contour_ids) -> tuple[dict[int, dict[str, str | None]], list[str]]:
    """``({contour_id: {name: value}}, names)`` for exporting given attributes.

    Every attribute of the dataset is a column, used or not, so the columns of an
    export do not depend on which objects it happens to contain. Only confirmed values
    are exported, and only for objects in the attribute's scope. "Cannot tell" is
    written as :data:`CANNOT_TELL`; not set stays empty.
    """
    names = [definition.name for definition in list_attributes(db, dataset_id)]
    values: dict[int, dict[str, str | None]] = defaultdict(dict)
    ids = list(contour_ids)
    if ids:
        for contour_id, entries in attributes_of_contours(db, ids).items():
            for entry in entries:
                if entry["status"] != STATUS_CONFIRMED or entry["out_of_scope"]:
                    continue
                values[contour_id][entry["name"]] = (CANNOT_TELL if entry["cannot_tell"]
                                                     else entry["value"])
    return values, names


def relationship_columns(db: Session, dataset_id: int,
                         contour_ids) -> tuple[dict[int, dict[str, str]], list[str]]:
    """``({contour_id: {column: "id;id"}}, columns)`` for exporting named relationships.

    Two columns per relationship type: ``<name>`` lists the objects this one points to,
    ``<name>_of`` the objects pointing to it (a symmetric type has just ``<name>``, with
    both directions). A type used for groups also gets ``<name>_group``: the ids of the
    groups the object is in, which is the id it shares with the other members, e.g. the
    same colony on every survey image. Ids are ``;``-separated so the cell stays one CSV
    field.
    """
    types = list_relationship_types(db, dataset_id)
    grouped_types = {
        type_id for (type_id,) in (
            db.query(ObjectRelationships.type_id)
            .join(RelationshipMembers, RelationshipMembers.relationship_id == ObjectRelationships.id)
            .filter(ObjectRelationships.dataset_id == dataset_id, RelationshipMembers.role.is_(None))
            .distinct())
    }
    columns = []
    for rel_type in types:
        columns.append(rel_type.name)
        if not rel_type.symmetric:
            columns.append(f"{rel_type.name}_of")
        if rel_type.id in grouped_types:
            columns.append(f"{rel_type.name}_group")
    out: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    ids = set(contour_ids)
    for edge in relationships_of_contours(db, ids):
        if edge.status != STATUS_CONFIRMED:
            continue
        name, symmetric = edge.type.name, edge.type.symmetric
        if edge.is_group:
            for member_id in ids.intersection(edge.member_ids):
                out[member_id][f"{name}_group"].append(edge.id)
            continue
        if edge.subject_id in ids:
            out[edge.subject_id][name].append(edge.object_id)
        if edge.object_id in ids:
            out[edge.object_id][name if symmetric else f"{name}_of"].append(edge.subject_id)
    return ({cid: {col: ";".join(map(str, sorted(v))) for col, v in cols.items()}
             for cid, cols in out.items()}, columns)


# ---------------------------------------------------------------------------
# Reading one image's graph
# ---------------------------------------------------------------------------

def image_scene_graph(db: Session, image_id: int) -> dict:
    """One image as a scene graph: the scene, its objects and every edge between them.

    The scene's attributes are the image's effective metadata. Objects carry their
    label, given attributes and the geometry metrics. Edges are ``part_of`` (from
    nesting) plus every named relationship touching an object of the image; an edge
    whose other end is in another image is included, with that end marked foreign.
    """
    # Local import: the metadata access module imports this one's neighbours.
    from app.database.contour_metrics import ContourMetrics
    from app.services.database_access.image_metadata import get_metadata

    image = db.get(Images, image_id)
    if image is None:
        raise SceneGraphNotFoundError(f"Image {image_id} does not exist.")

    contours = (db.query(Contours, Labels.name)
                .join(Masks, Masks.id == Contours.mask_id)
                .outerjoin(Labels, Labels.id == Contours.label_id)
                .filter(Masks.image_id == image_id, Contours.temporary == False)  # noqa: E712
                .order_by(Contours.id)
                .all())
    ids = [contour.id for contour, _ in contours]
    attributes = attributes_of_contours(db, ids)

    metrics: dict[int, dict[str, list]] = defaultdict(dict)
    if ids:
        for row in (db.query(ContourMetrics)
                    .filter(ContourMetrics.contour_id.in_(ids), ContourMetrics.stale == False)  # noqa: E712
                    .order_by(ContourMetrics.metric_key, ContourMetrics.component)):
            metrics[row.contour_id].setdefault(row.metric_key, []).append(row.value)

    objects = [{
        "id": contour.id,
        "label_id": contour.label_id,
        "label": label_name,
        "parent_id": contour.parent_id,
        "author_username": contour.author_username,
        "origin": contour.origin,
        "reviewed": bool(contour.reviewed_by),
        "attributes": attributes.get(contour.id, []),
        "metrics": {key: (values[0] if len(values) == 1 else values)
                    for key, values in metrics.get(contour.id, {}).items()},
    } for contour, label_name in contours]

    on_image = set(ids)
    edges = [{"type": "part_of", "subject_id": contour.id, "object_id": contour.parent_id,
              "builtin": True}
             for contour, _ in contours if contour.parent_id is not None]
    groups = []
    touching = relationships_of_contours(db, ids)
    for edge in touching:
        entry = edge_to_dict(edge)
        entry["builtin"] = False
        entry["foreign_ends"] = [end for end in edge.member_ids if end not in on_image]
        (edges if edge.is_edge else groups).append(entry)
    # Where each member of a group lives, so a member on another image can be opened.
    foreign = {end for group in groups for end in group["foreign_ends"]}
    image_of = dict(db.query(Contours.id, Masks.image_id).join(Masks, Masks.id == Contours.mask_id)
                    .filter(Contours.id.in_(foreign)).all()) if foreign else {}
    for group in groups:
        group["member_images"] = {str(m["contour_id"]): image_of.get(m["contour_id"], image_id)
                                  for m in group["members"]}

    return {
        "scene": {"image_id": image.id, "dataset_id": image.dataset_id,
                  "file_name": image.file_name, "metadata": get_metadata(db, image.id)},
        "objects": objects,
        "relationships": edges,
        # Undirected groups touching this image (members may be on other images).
        "groups": groups,
    }
