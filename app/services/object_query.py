r"""Find objects across a dataset by label, attributes, image metadata and relationships.

This is the query side of the scene graph: *all coral fragments of species X from
images where treatment = heat that are attached to substrate*. The question is a small,
checked spec (:class:`ObjectQuery`), compiled to SQL by code here. Nothing writes SQL
from free text. A later research-question assistant (#86) can produce a spec, and this
module validates it like any other.

The result is the flat export table the quantification page already produces (one row
per object, ``meta_*``, ``attr_*``, ``rel_*`` and metric columns), restricted to the
objects that match. Measurements reuse that path, so units follow the same
all-or-nothing scale rule and the numbers match the quantification page.

Measured attributes (metrics) can be filtered on too: *area > 2 cm²*, *L\* < 40*. Stored
metric values are pixel-native, so a threshold is read in the dataset's display unit
(physical when every contributing image shares one unit, pixels otherwise) and each
object's value is converted by its own image's scale before the comparison.

Two more kinds of condition answer questions like *coral fragments with at least 50
polyps*: a **child count** (direct children, optionally of some labels) and a **derived
metric** (the dataset's own formulas, e.g. polyp density). Derived values are computed in
pandas by the quantification path, so those conditions are applied after the SQL ones.

:func:`run_query` returns the whole table (the CSV); :func:`query_page` returns one page
of light items for the data manager's object grid, with a total and per-label counts.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session, aliased

from app.database.contour_metrics import ContourMetrics
from app.database.contours import Contours
from app.database.images import Images
from app.database.labels import Labels
from app.database.masks import Masks
from app.database.scene_graph import (
    STATUS_CONFIRMED,
    ObjectAttributeDefinitions,
    ObjectAttributes,
    ObjectRelationships,
    RelationshipTypes,
)
from app.exceptions import InvalidMetadataError, InvalidSceneGraphError
from app.services.database_access import image_metadata as metadata_db
from app.services.database_access import scene_graph as graph_db
from app.services.metadata_types import ORDERED_TYPES, MetadataValueType, coerce

Op = Literal["eq", "ne", "in", "lt", "lte", "gt", "gte", "set", "not_set", "cannot_tell"]

#: Operators that compare against the sortable ``value_num`` and therefore need an
#: ordered type (number, date, boolean).
_RANGE_OPS = {"lt", "lte", "gt", "gte"}

DEFAULT_METRICS = ["area", "perimeter", "circularity", "max_diameter"]


#: Operators a metric condition accepts. Metrics are numbers: no vocabulary to match
#: with 'in', and no "cannot tell".
_METRIC_OPS = {"eq", "ne", "lt", "lte", "gt", "gte", "set", "not_set"}


#: Operators a child count accepts: a count always exists (it can be 0).
_COUNT_OPS = {"eq", "ne", "lt", "lte", "gt", "gte"}

#: The workflow phases an image's status is read on (see ``app.services.image_status``).
StatusPhase = Literal["overall", "calibrate", "annotate", "review"]
_STATUS_OPS = {"eq", "ne", "in"}


class ChildCount(BaseModel):
    """The number of the object's direct children, e.g. the polyps of a coral fragment."""
    label_ids: list[int] = Field(default_factory=list, description="Only children of these labels; empty = any.")


class Condition(BaseModel):
    """One filter on a given attribute, an image-metadata key, a measured or derived
    metric, or the number of the object's children."""
    attribute: str | None = None
    metadata: str | None = None
    metric: str | None = Field(default=None, description="A metric key, e.g. 'area' or 'mean_color_lab'.")
    derived: str | None = Field(default=None, description="The key of one of the dataset's derived metrics.")
    child_count: ChildCount | None = None
    image_status: StatusPhase | None = Field(
        default=None, description="A workflow phase of the object's image; the value is its state: "
                                  "not_started, in_progress or finished (review also: blocked).")
    component: int = Field(default=0, ge=0,
                           description="For multi-value metrics: 0/1/2 = L*/a*/b* of mean_color_lab.")
    op: Op = "eq"
    value: str | float | bool | None = None
    values: list[str | float | bool] = Field(default_factory=list, description="For op 'in'.")

    @model_validator(mode="after")
    def _one_subject(self):
        subjects = (self.attribute, self.metadata, self.metric, self.derived, self.child_count,
                    self.image_status)
        if sum(x is not None for x in subjects) != 1:
            raise ValueError("A condition names exactly one of 'attribute', 'metadata', 'metric', "
                             "'derived', 'child_count' or 'image_status'.")
        if self.op == "cannot_tell" and self.attribute is None:
            raise ValueError("'cannot_tell' applies to attributes only.")
        if (self.metric is not None or self.derived is not None) and self.op not in _METRIC_OPS:
            raise ValueError(f"A metric condition takes one of {', '.join(sorted(_METRIC_OPS))}.")
        if self.image_status is not None and self.op not in _STATUS_OPS:
            raise ValueError(f"An image status takes one of {', '.join(sorted(_STATUS_OPS))}.")
        if self.child_count is not None and self.op not in _COUNT_OPS:
            raise ValueError(f"A child count takes one of {', '.join(sorted(_COUNT_OPS))}.")
        return self


class RelatedCondition(BaseModel):
    """The object must have (or, with ``negate``, must not have) such a relationship."""
    type: str
    direction: Literal["out", "in", "any"] = "out"
    label_id: int | None = Field(default=None, description="Label of the object at the other end.")
    negate: bool = False


class ObjectQuery(BaseModel):
    label_ids: list[int] = Field(default_factory=list, description="Empty = every label.")
    image_ids: list[int] | None = None
    where: list[Condition] = Field(default_factory=list)
    related: list[RelatedCondition] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=lambda: list(DEFAULT_METRICS))
    exclude_not_fully_annotated: bool = False
    exclude_unreviewed: bool = False


def _value_text(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def _typed(value, value_type: str, label: str) -> tuple[str, float | None]:
    """Coerce a comparison value by the attribute's / key's type, as stored values are."""
    try:
        return coerce(_value_text(value), value_type)
    except InvalidMetadataError as exc:
        raise InvalidSceneGraphError(f"{label}: {exc}") from exc


def _compare(text_col, num_col, condition: Condition, value_type: str, label: str):
    """The SQL comparison for a value-carrying operator."""
    op = condition.op
    if op in _RANGE_OPS:
        if MetadataValueType(value_type) not in ORDERED_TYPES:
            raise InvalidSceneGraphError(f"{label} is {value_type}; '{op}' needs a number, date or yes/no.")
        _, number = _typed(condition.value, value_type, label)
        return {"lt": num_col < number, "lte": num_col <= number,
                "gt": num_col > number, "gte": num_col >= number}[op]
    if op == "in":
        if not condition.values:
            raise InvalidSceneGraphError(f"{label}: 'in' needs a list of values.")
        return text_col.in_([_typed(v, value_type, label)[0] for v in condition.values])
    if condition.value is None:
        raise InvalidSceneGraphError(f"{label}: '{op}' needs a value.")
    text, _ = _typed(condition.value, value_type, label)
    return text_col == text if op == "eq" else text_col != text


def _attribute_filter(db: Session, dataset_id: int, condition: Condition):
    definition = graph_db.find_attribute(db, dataset_id, condition.attribute)
    if definition is None:
        raise InvalidSceneGraphError(f"This dataset has no attribute '{condition.attribute}'.")
    label = f"Attribute '{definition.name}'"
    row = select(ObjectAttributes.id).where(
        ObjectAttributes.contour_id == Contours.id,
        ObjectAttributes.attribute_id == definition.id,
        ObjectAttributes.status == STATUS_CONFIRMED,
    )
    if condition.op == "not_set":
        return ~exists(row)
    if condition.op == "set":
        return exists(row.where(ObjectAttributes.value.is_not(None)))
    if condition.op == "cannot_tell":
        return exists(row.where(ObjectAttributes.value.is_(None)))
    return exists(row.where(_compare(ObjectAttributes.value, ObjectAttributes.value_num,
                                     condition, definition.value_type, label)))


def _metadata_filter(db: Session, dataset_id: int, condition: Condition):
    key = metadata_db.normalize_key(condition.metadata)
    descriptor = metadata_db.get_key(db, dataset_id, key)
    if descriptor is None:
        raise InvalidSceneGraphError(f"This dataset has no metadata key '{key}'.")
    eff = metadata_db.effective_metadata()
    row = select(eff.c.image_id).where(eff.c.image_id == Images.id, eff.c.key == key)
    if condition.op == "not_set":
        return ~exists(row)
    if condition.op == "set":
        return exists(row)
    return exists(row.where(_compare(eff.c.value, eff.c.value_num, condition,
                                     descriptor.value_type, f"Metadata '{key}'")))


def _metric_filter(condition: Condition, display_physical: bool):
    """An object matches when its fresh value of the metric component passes the test.

    With ``display_physical`` the stored pixel value is converted by the object's own
    image scale (``Images`` is the outer query's row), so one threshold in mm² means the
    same on every image whatever its resolution.
    """
    # Local imports: the quantification modules import the database-access layer.
    from iquana_toolbox.quantification import METRIC_REGISTRY
    from app.services.database_access.datasets import _AREA_METRIC_KEYS, _LENGTH_METRIC_KEYS

    metric = METRIC_REGISTRY.get(condition.metric)
    if metric is None:
        raise InvalidSceneGraphError(f"Unknown metric '{condition.metric}'.")
    if condition.component >= metric.value_dim:
        raise InvalidSceneGraphError(
            f"Metric '{condition.metric}' has {metric.value_dim} component(s); "
            f"component {condition.component} does not exist.")
    row = select(ContourMetrics.contour_id).where(
        ContourMetrics.contour_id == Contours.id,
        ContourMetrics.metric_key == condition.metric,
        ContourMetrics.component == condition.component,
        ContourMetrics.stale == False,  # noqa: E712
    )
    if condition.op == "not_set":
        return ~exists(row)
    if condition.op == "set":
        return exists(row)

    threshold = _threshold(condition, f"Metric '{condition.metric}'")
    value = ContourMetrics.value
    if display_physical and condition.metric in _AREA_METRIC_KEYS:
        value = value * Images.scale_x * Images.scale_y
    elif display_physical and condition.metric in _LENGTH_METRIC_KEYS:
        value = value * Images.scale_x
    return exists(row.where(_numeric_test(value, condition.op, threshold)))


def _threshold(condition: Condition, label: str) -> float:
    if isinstance(condition.value, bool) or condition.value is None:
        raise InvalidSceneGraphError(f"{label}: '{condition.op}' needs a number.")
    try:
        return float(condition.value)
    except (TypeError, ValueError):
        raise InvalidSceneGraphError(f"{label}: '{condition.value}' is not a number.")


def _numeric_test(value, op: str, threshold: float):
    """``value <op> threshold`` for a SQL column or a pandas series alike."""
    return {"eq": lambda: value == threshold, "ne": lambda: value != threshold,
            "lt": lambda: value < threshold, "lte": lambda: value <= threshold,
            "gt": lambda: value > threshold, "gte": lambda: value >= threshold}[op]()


def _child_count_filter(db: Session, dataset_id: int, condition: Condition, query: "ObjectQuery"):
    """How many direct children the object has, optionally only of some labels.

    Counts what the query itself would count: with unreviewed objects excluded, only
    reviewed children. Children share their parent's mask, so the fully-annotated switch
    needs nothing extra here.
    """
    label_ids = condition.child_count.label_ids
    known = {row.id for row in db.query(Labels.id).filter(Labels.dataset_id == dataset_id,
                                                          Labels.id.in_(label_ids))} if label_ids else set()
    if set(label_ids) - known:
        missing = ", ".join(str(i) for i in sorted(set(label_ids) - known))
        raise InvalidSceneGraphError(f"This dataset has no label with id {missing}.")
    child = aliased(Contours)
    count = select(func.count(child.id)).where(child.parent_id == Contours.id,
                                               child.temporary == False)  # noqa: E712
    if label_ids:
        count = count.where(child.label_id.in_(label_ids))
    if query.exclude_unreviewed:
        count = count.where(child.reviewed_by.any())
    return _numeric_test(count.scalar_subquery(), condition.op, _threshold(condition, "Child count"))


def _derived_keep(db: Session, dataset_id: int, query: "ObjectQuery",
                  status: dict) -> set[int] | None:
    """Ids of the objects passing every derived-metric condition; None when there is none.

    Derived values are computed in pandas, not SQL (see ``app.services.derived_metrics``),
    over the same scope the quantification page uses, in its display unit. An object the
    formula does not apply to (another label, a division by zero) has no value: it fails
    every comparison and matches only ``not_set``.
    """
    conditions = [c for c in query.where if c.derived is not None]
    if not conditions:
        return None
    from app.services.database_access.datasets import _derived_metric_values

    everything, _, objects, values = _derived_metric_values(
        db, dataset_id, query.exclude_not_fully_annotated, query.exclude_unreviewed, status)
    by_key = {item.definition.key: item for item in everything}
    keep: set[int] | None = None
    for condition in conditions:
        item = by_key.get(condition.derived)
        if item is None:
            raise InvalidSceneGraphError(f"This dataset has no derived metric '{condition.derived}'.")
        if not item.ok:
            raise InvalidSceneGraphError(
                f"Derived metric '{condition.derived}' cannot be computed: {'; '.join(item.problems)}")
        ids = objects.index if objects is not None else pd.Index([])
        series = values.get(condition.derived, pd.Series(dtype=float)).reindex(ids)
        if condition.op == "set":
            passing = series.notna()
        elif condition.op == "not_set":
            passing = series.isna()
        else:
            passing = _numeric_test(series, condition.op, _threshold(condition, f"Derived metric '{condition.derived}'"))
            passing = passing & series.notna()
        matched = {int(i) for i in series.index[passing.to_numpy(dtype=bool)]}
        keep = matched if keep is None else keep & matched
    return keep


def scale_status(db: Session, dataset_id: int, query: ObjectQuery) -> dict:
    """The unit metric thresholds are read in and metric columns are reported in.

    The same all-or-nothing decision the quantification page makes, so a threshold
    typed against a number on that page means the same thing here.
    """
    from app.services.database_access.datasets import _resolve_scale_display
    return _resolve_scale_display(dataset_id, query.exclude_not_fully_annotated,
                                  query.exclude_unreviewed, db)


def _status_filter(db: Session, dataset_id: int, condition: Condition):
    """The image is in the given state of a workflow phase (calibrated, fully annotated...).

    Status is computed per image by ``app.services.image_status`` (calibration counts,
    mask flags, open rejections), not stored, so the matching image ids are worked out
    here and the query filters on them.
    """
    from app.services import image_status as status_service

    phase = condition.image_status
    allowed = (status_service.OVERALL_STATES if phase == "overall"
               else status_service.states_for_phase(phase))
    wanted = condition.values if condition.op == "in" else [condition.value]
    unknown = [f"'{v}'" for v in wanted if v not in allowed]
    if unknown or not wanted:
        raise InvalidSceneGraphError(
            f"Image status '{phase}': {', '.join(unknown) or 'no value'} is not one of {', '.join(allowed)}.")
    images = db.query(Images).filter(Images.dataset_id == dataset_id).all()
    statuses = status_service.status_for_images(db, images)
    state_of = {image_id: (entry["status"] if phase == "overall" else entry["phases"][phase])
                for image_id, entry in statuses.items()}
    matching = [i for i, state in state_of.items() if (state in wanted) != (condition.op == "ne")]
    return Images.id.in_(matching)


def _related_filter(db: Session, dataset_id: int, condition: RelatedCondition):
    """The object takes part in a relationship of the type (optionally with an object of
    some label at another end).

    For an edge the direction counts: ``out`` = the object is its subject, ``in`` = its
    object. A group (members without roles) has no direction, so it matches any.
    """
    from app.database.scene_graph import ROLE_OBJECT, ROLE_SUBJECT, RelationshipMembers

    rel_type = graph_db.find_relationship_type(db, dataset_id, condition.type)
    if rel_type is None:
        raise InvalidSceneGraphError(f"This dataset has no relationship '{condition.type}'.")
    rel = ObjectRelationships
    mine = aliased(RelationshipMembers)
    theirs = aliased(RelationshipMembers)
    other = aliased(Contours)
    direction = "any" if rel_type.symmetric else condition.direction
    roles = {"out": (ROLE_SUBJECT, ROLE_OBJECT), "in": (ROLE_OBJECT, ROLE_SUBJECT)}.get(direction)
    row = (
        select(rel.id)
        .join(mine, mine.relationship_id == rel.id)
        .join(theirs, theirs.relationship_id == rel.id)
        .join(other, other.id == theirs.contour_id)
        .where(rel.type_id == rel_type.id, rel.status == STATUS_CONFIRMED,
               mine.contour_id == Contours.id, theirs.contour_id != Contours.id)
    )
    if roles is not None:
        row = row.where(or_(mine.role.is_(None), mine.role == roles[0]),
                        or_(theirs.role.is_(None), theirs.role == roles[1]))
    if condition.label_id is not None:
        row = row.where(other.label_id == condition.label_id)
    clause = exists(row.correlate(Contours))
    return ~clause if condition.negate else clause


def _filtered(db: Session, dataset_id: int, query: ObjectQuery, entities, display_physical: bool | None):
    """``db.query(*entities)`` over the objects matching every SQL-side part of ``query``.

    Everything but the derived-metric conditions, which :func:`_derived_keep` applies.
    """
    sql = (
        db.query(*entities)
        .select_from(Contours)
        .join(Masks, Masks.id == Contours.mask_id)
        .join(Images, Images.id == Masks.image_id)
        .join(Labels, Labels.id == Contours.label_id)
        .filter(Images.dataset_id == dataset_id, Contours.temporary == False)  # noqa: E712
    )
    if query.label_ids:
        sql = sql.filter(Contours.label_id.in_(query.label_ids))
    if query.image_ids is not None:
        sql = sql.filter(Images.id.in_(query.image_ids))
    if query.exclude_not_fully_annotated:
        sql = sql.filter(Masks.fully_annotated == True)  # noqa: E712
    if query.exclude_unreviewed:
        sql = sql.filter(Contours.reviewed_by.any())
    if display_physical is None and any(c.metric for c in query.where):
        display_physical = scale_status(db, dataset_id, query)["display_physical"]
    for condition in query.where:
        if condition.metric is not None:
            sql = sql.filter(_metric_filter(condition, bool(display_physical)))
        elif condition.attribute is not None:
            sql = sql.filter(_attribute_filter(db, dataset_id, condition))
        elif condition.metadata is not None:
            sql = sql.filter(_metadata_filter(db, dataset_id, condition))
        elif condition.image_status is not None:
            sql = sql.filter(_status_filter(db, dataset_id, condition))
        elif condition.child_count is not None:
            sql = sql.filter(_child_count_filter(db, dataset_id, condition, query))
    for condition in query.related:
        sql = sql.filter(_related_filter(db, dataset_id, condition))
    return sql.order_by(Images.id, Contours.id)


def matching_rows(db: Session, dataset_id: int, query: ObjectQuery,
                  display_physical: bool | None = None, status: dict | None = None):
    """The ``(Contours, file_name, Labels, image_id)`` rows matching ``query``.

    Same row shape as the quantification export, which is what makes the rest of that
    path reusable. Metric conditions compare against fresh values only; :func:`run_query`
    computes the stale ones first. ``display_physical`` is the unit decision for metric
    thresholds; it is resolved here when not passed.

    :raises InvalidSceneGraphError: for an unknown attribute, key, label, relationship or
        derived metric, or a value that its type cannot represent.
    """
    if status is None and any(c.derived for c in query.where):
        status = scale_status(db, dataset_id, query)
    if display_physical is None and status is not None:
        display_physical = status["display_physical"]
    rows = _filtered(db, dataset_id, query, (Contours, Images.file_name, Labels, Images.id),
                     display_physical).all()
    keep = _derived_keep(db, dataset_id, query, status) if status is not None else None
    return rows if keep is None else [row for row in rows if row[0].id in keep]


def _prepare(db: Session, dataset_id: int, query: ObjectQuery, sort_metric: str | None = None) -> dict:
    """Check the metric keys, bring the needed metric tiers up to date, decide the unit.

    Metric tiers that are computed lazily (appearance, contextual, relational) are
    computed for the metrics shown, those filtered on, and the inputs of the derived
    metrics filtered on, so that a filter never runs against values that do not exist yet.
    """
    # Local imports: the quantification modules import the database-access layer.
    from iquana_toolbox.quantification import METRIC_REGISTRY
    from app.services import quantification
    from app.services.database_access import derived_metrics as derived_db

    filtered = [c.metric for c in query.where if c.metric is not None]
    unknown = [key for key in [*query.metrics, *filtered] if key not in METRIC_REGISTRY]
    if unknown:
        raise InvalidSceneGraphError(f"Unknown metric(s): {', '.join(unknown)}.")
    needed = {*query.metrics, *filtered, *([sort_metric] if sort_metric in METRIC_REGISTRY else [])}
    if sort_metric and sort_metric not in METRIC_REGISTRY:
        needed |= derived_db.required_metric_keys(db, dataset_id)
    if any(c.derived for c in query.where):
        needed |= derived_db.required_metric_keys(db, dataset_id)

    compute = {
        "geometry": quantification.compute_geometry_metrics_for_dataset,
        "appearance": quantification.compute_appearance_metrics_for_dataset,
        "contextual": quantification.compute_contextual_metrics_for_dataset,
        "relational": quantification.compute_relational_metrics_for_dataset,
    }
    for tier in {METRIC_REGISTRY[key].tier.value for key in needed if key in METRIC_REGISTRY}:
        compute[tier](db, dataset_id, only_stale=True)
    return scale_status(db, dataset_id, query)


def run_query(db: Session, dataset_id: int, query: ObjectQuery) -> pd.DataFrame:
    """The flat table of the matching objects, with the requested metrics.

    The unit decision is in ``df.attrs["scale_status"]``.
    """
    from app.services.database_access.datasets import _dataset_df_from_profile

    status = _prepare(db, dataset_id, query)
    rows = matching_rows(db, dataset_id, query, status=status)
    df = _dataset_df_from_profile(
        rows, dataset_id, {key: None for key in query.metrics}, db,
        query.exclude_not_fully_annotated, query.exclude_unreviewed,
    )
    df.attrs["scale_status"] = status
    return df


#: Columns of the export table that an item of a page already carries as a field.
_IDENTITY_COLUMNS = {"file_name", "label", "label_id", "contour_id", "parent_id", "coords_x", "coords_y"}


def _crop_versions(db: Session, contours: list[Contours]) -> dict[int, str]:
    """A short stamp per object that changes when its crop would look different.

    What a crop draws: the object's outline and label, and its children's outlines and
    labels. Stamped from the edit times and ids rather than the points, so a page of a
    hundred coral fragments does not read every polyp's outline. The crop's disk cache
    is keyed by the points themselves (see ``app.services.object_crops``); this stamp only
    tells the browser when to ask again.
    """
    import hashlib

    ids = [c.id for c in contours]
    children: dict[int, tuple] = {}
    if ids:
        for parent_id, count, max_id, edited, label_sum in (
            db.query(Contours.parent_id, func.count(Contours.id), func.max(Contours.id),
                     func.max(Contours.geometry_edited_at), func.sum(Contours.label_id))
            .filter(Contours.parent_id.in_(ids), Contours.temporary == False)  # noqa: E712
            .group_by(Contours.parent_id)
        ):
            children[parent_id] = (count, max_id, str(edited), label_sum)
    stamps = {}
    for contour in contours:
        raw = repr((contour.label_id, str(contour.geometry_edited_at), len(contour.x or []),
                    children.get(contour.id)))
        stamps[contour.id] = hashlib.sha1(raw.encode()).hexdigest()[:12]
    return stamps


def _column_units(query: ObjectQuery, dataset_id: int, db: Session, display_unit: str) -> dict[str, str]:
    """The unit of every metric column of the table (direct and derived), as the
    quantification page shows it."""
    from iquana_toolbox.quantification import METRIC_REGISTRY
    from iquana_toolbox.quantification.registry import resolve_unit
    from app.services.database_access import derived_metrics as derived_db
    from app.services.database_access.datasets import _metric_column_name
    from app.services.derived_metrics import unit_for_exponent

    units = {}
    for key in query.metrics:
        metric = METRIC_REGISTRY[key]
        for component in range(metric.value_dim):
            units[_metric_column_name(key, component)] = resolve_unit(metric.unit_kind, display_unit)
    everything, _, _ = derived_db.resolve_for_dataset(db, dataset_id)
    for item in everything:
        if item.ok:
            units[item.definition.key] = unit_for_exponent(item.exponent, display_unit)
    return units


def _bbox(contour: Contours, width: int, height: int) -> list[float]:
    """``[x0, y0, x1, y1]`` in image pixels; outlines are stored normalised to 0..1."""
    xs, ys = contour.x or [0.0], contour.y or [0.0]
    return [min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height]


def query_page(db: Session, dataset_id: int, query: ObjectQuery, limit: int, offset: int,
               sort=None, include_index: bool = False) -> dict:
    """One page of the matching objects, light enough to draw a grid of crops from.

    Only ids are fetched for every match, to count them and to count them per label;
    outlines and values are read for the page alone. ``label_counts`` ignore the
    query's own label filter, so a label chip can say how many objects choosing it
    would show under the other filters. ``sort`` (an ``object_sort.ObjectSort``) orders the
    matches with the review queue's methods before the page is cut.
    """
    from app.services import object_sort
    from app.services.database_access.datasets import _dataset_df_from_profile

    sort = sort or object_sort.ObjectSort()
    status = _prepare(db, dataset_id, query, sort.metric if sort.method == object_sort.MEASUREMENT else None)
    any_label = query.model_copy(update={"label_ids": []})
    id_rows = _filtered(db, dataset_id, any_label,
                        (Contours.id, Contours.label_id, Images.id, Contours.mask_id),
                        status["display_physical"]).all()
    keep = _derived_keep(db, dataset_id, query, status)
    if keep is not None:
        id_rows = [row for row in id_rows if row[0] in keep]

    label_counts: dict[int, int] = {}
    for row in id_rows:
        label_counts[row.label_id] = label_counts.get(row.label_id, 0) + 1
    wanted = set(query.label_ids)
    matched = object_sort.sort_ids(
        db, dataset_id, [(row[0], row[2]) for row in id_rows if not wanted or row.label_id in wanted],
        sort, status, query.exclude_not_fully_annotated, query.exclude_unreviewed)
    page_ids = matched[offset:offset + limit]

    rows = []
    if page_ids:
        by_id = {
            row[0].id: row for row in (
                db.query(Contours, Images.file_name, Labels, Images.id, Images.width, Images.height)
                .join(Masks, Masks.id == Contours.mask_id)
                .join(Images, Images.id == Masks.image_id)
                .join(Labels, Labels.id == Contours.label_id)
                .filter(Contours.id.in_(page_ids))
            )
        }
        rows = [by_id[i] for i in page_ids if i in by_id]
    df = _dataset_df_from_profile(
        rows, dataset_id, {key: None for key in query.metrics}, db,
        query.exclude_not_fully_annotated, query.exclude_unreviewed,
    )
    versions = _crop_versions(db, [row[0] for row in rows])
    value_columns = [c for c in df.columns if c not in _IDENTITY_COLUMNS]
    records = df[value_columns].astype(object).where(df[value_columns].notna(), None).to_dict(orient="records") \
        if rows else []

    items = []
    for (contour, file_name, label, image_id, width, height), values in zip(rows, records):
        items.append({
            "id": contour.id,
            "image_id": image_id,
            "file_name": file_name,
            "label_id": contour.label_id,
            "label": label.name,
            "parent_id": contour.parent_id,
            "mask_id": contour.mask_id,
            "bbox": _bbox(contour, width, height),
            "image_size": [width, height],
            "crop_version": versions[contour.id],
            "values": {key: value for key, value in values.items() if value is not None},
        })
    index = None
    if include_index:
        # Every match in grid order, light enough to select them all or start a queue.
        by_id = {row[0]: row for row in id_rows}
        index = [{"id": i, "label_id": by_id[i][1], "image_id": by_id[i][2], "mask_id": by_id[i][3]}
                 for i in matched]
    return {
        "index": index,
        "total": len(matched),
        "offset": offset,
        "limit": limit,
        "label_counts": {str(k): v for k, v in label_counts.items()},
        "scale_status": status,
        "units": _column_units(query, dataset_id, db, status["display_unit"]),
        "items": items,
    }


def _is_object_condition(condition: Condition) -> bool:
    """True for a condition about the object itself, False for one about its image."""
    return condition.metadata is None and condition.image_status is None


def match_images(db: Session, dataset_id: int, query: ObjectQuery) -> dict:
    """The images a query selects, for the data manager when no label is chosen.

    Conditions on the image (metadata, status, fully annotated) select images directly,
    with or without objects on them. Conditions on objects (attribute, measurement,
    derived measurement, child count, relationship) select the images that hold at
    least one object meeting all of them. ``label_counts`` are the objects matching the
    query per label, as in :func:`query_page`, so the label chips have their numbers.
    """
    status = _prepare(db, dataset_id, query)
    any_label = query.model_copy(update={"label_ids": []})
    rows = _filtered(db, dataset_id, any_label, (Contours.id, Contours.label_id, Images.id),
                     status["display_physical"]).all()
    keep = _derived_keep(db, dataset_id, query, status)
    if keep is not None:
        rows = [row for row in rows if row[0] in keep]
    label_counts: dict[str, int] = {}
    for _, label_id, _ in rows:
        label_counts[str(label_id)] = label_counts.get(str(label_id), 0) + 1

    wanted = set(query.label_ids)
    if wanted or query.related or any(_is_object_condition(c) for c in query.where):
        image_ids = sorted({image_id for _, label_id, image_id in rows if not wanted or label_id in wanted})
    else:
        sql = db.query(Images.id).filter(Images.dataset_id == dataset_id)
        if query.image_ids is not None:
            sql = sql.filter(Images.id.in_(query.image_ids))
        if query.exclude_not_fully_annotated:
            sql = sql.filter(exists(select(Masks.id).where(Masks.image_id == Images.id,
                                                           Masks.fully_annotated == True)))  # noqa: E712
        for condition in query.where:
            if condition.metadata is not None:
                sql = sql.filter(_metadata_filter(db, dataset_id, condition))
            else:
                sql = sql.filter(_status_filter(db, dataset_id, condition))
        image_ids = sorted(row[0] for row in sql)
    return {"image_ids": image_ids, "total": len(image_ids), "label_counts": label_counts,
            "scale_status": status, "units": _column_units(query, dataset_id, db, status["display_unit"])}
