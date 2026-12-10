"""Annotation preparation: description and goal -> measurements -> label space.

The LLM translates; code decides. :func:`reference_problems` runs as the validator of the
LLM's answer (Instructor sends any problem back and the model retries), so a plan that
reaches :func:`check` refers only to metrics in the catalog and labels and attributes in
its own label space. :func:`check` then gives every measurement a status and compiles it
into what applying it adds to a dataset: metric keys for the quantification profile and
derived-metric definitions (see ``app.services.derived_metrics``).

Grouping by image metadata is resolved at query time by the quantification summary, so a
plan never copies metadata onto objects. A group-by key the data does not have yet makes
the measurement ``needs_metadata``: the user can still add the column.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from iquana_toolbox.quantification import list_metrics
from sqlalchemy.orm import Session

from app.schemas.annotation_plan import (
    AnnotationPlanRefineRequest,
    AnnotationPlanRequest,
    AnnotationPlanResponse,
    AttributeQuantity,
    CompiledDerivedMetric,
    CompiledMeasurement,
    CountQuantity,
    MeasurementCheck,
    MeasurementDraft,
    MetricQuantity,
    PlanDraft,
    RatioQuantity,
)
from app.schemas.label_space import DraftLabel
from app.services import derived_metrics as derived
from app.services import llm
from app.services.ai_services.label_space import LABEL_RULES, _count, _depth
from app.services.credentials import LlmConfig
from app.services.metadata_types import GROUPABLE_TYPES

_INTRO = """You help people prepare the annotation of an image dataset.
The user describes what the data is, where it comes from and what they want to achieve.
You answer with:
1. `measurements`: the numbers that achieve the goal, in the grammar below.
2. `labels`: the label space (labels with attributes) that has to be annotated so that
   every measurement can be computed. Nothing more.

"""

#: The measurement grammar and the label rules. Shared with the setup assistant.
PLAN_RULES = """Measurement grammar. Every measurement has:
- `subject`: the label whose objects are measured (one row per object).
- `quantity`, one of:
  - `metric`: a key from the metric catalog in the user message, computed from the
    subject's outline or pixels. Never invent a key.
  - `count`: how many objects of another label lie inside each subject object. That label
    must be nested under the subject in `labels`.
  - `attribute`: a value annotators record on each subject object. The attribute must be
    on the subject label in `labels`.
  - `ratio`: a `metric` or `count` divided by a `metric` or `count` of the same subject,
    e.g. polyps per area = count(Polyp) / metric(area).
- `group_by`: up to 3 image-metadata keys or attributes to compare across, e.g. a
  treatment. Prefer metadata keys the user listed. Never copy metadata into attributes:
  a value that is the same for the whole image stays metadata.
- `aggregate`: mean, median, sum, count, or share (the fraction per value of a yes/no or
  categorical attribute; only with an `attribute` quantity).

Rules for measurements:
- Set `requested` to true for what the description asks for. Suggest at most 3 more that
  clearly serve the goal, with `requested` false.
- Give each measurement a short name and a one-sentence rationale.
- If the description asks for something the grammar cannot say (volumes, tracking the
  same object across images, anything over time per object), do not force it: list it in
  `not_expressible` with the reason.
- If the answer to a question would change the label space and the description does not
  say it (e.g. whether an image can show two species), add it to `open_questions`.

Rules for the label space:
""" + LABEL_RULES + """
- Add only labels and attributes that a measurement needs, plus the parents they are
  part of. If the user already has labels, keep them and extend them."""

_SYSTEM_PROMPT = _INTRO + PLAN_RULES

PROMPT = llm.Prompt(name="annotation_plan", system=_SYSTEM_PROMPT)

#: Quantities that come in a physical unit only when the images have a scale.
_SCALED_UNIT_KINDS = {"length", "area"}


# -- The label tree -------------------------------------------------------------------

@dataclass
class _Node:
    label: DraftLabel
    ancestors: list[str]  # lower-case names, nearest first


def _index(labels: list[DraftLabel]) -> dict[str, _Node]:
    nodes: dict[str, _Node] = {}

    def walk(items: list[DraftLabel], ancestors: list[str]) -> None:
        for item in items:
            key = item.name.strip().lower()
            nodes.setdefault(key, _Node(item, ancestors))
            walk(item.children, [key, *ancestors])

    walk(labels, [])
    return nodes


def _find_attribute(node: _Node, name: str):
    return next((attribute for attribute in node.label.attributes
                 if attribute.name.strip().lower() == name.strip().lower()), None)


def _has_attribute(node: _Node, name: str) -> bool:
    return _find_attribute(node, name) is not None


def _catalog() -> dict[str, dict]:
    return {metric["key"]: metric for metric in list_metrics()}


# -- Checks that the LLM can fix -----------------------------------------------------

def _quantity_problems(measurement: MeasurementDraft, quantity, subject: _Node | None,
                       nodes: dict[str, _Node], metrics: dict[str, dict], in_ratio: bool) -> list[str]:
    where = f"'{measurement.name}'"
    if isinstance(quantity, MetricQuantity):
        metric = metrics.get(quantity.metric)
        if metric is None:
            return [f"{where}: '{quantity.metric}' is not in the metric catalog."]
        if in_ratio and metric.get("value_dim", 1) > 1:
            return [f"{where}: '{quantity.metric}' has several components and cannot be part of a ratio."]
        return []
    if isinstance(quantity, CountQuantity):
        child = nodes.get(quantity.label.strip().lower())
        if child is None:
            return [f"{where}: counts '{quantity.label}', which is not in labels."]
        if subject is not None and subject.label.name.strip().lower() not in child.ancestors:
            return [f"{where}: '{quantity.label}' must be nested under '{subject.label.name}' to be counted in it."]
        return []
    if isinstance(quantity, AttributeQuantity):
        if subject is not None and not _has_attribute(subject, quantity.attribute):
            return [f"{where}: '{subject.label.name}' has no attribute '{quantity.attribute}'."]
        return []
    if isinstance(quantity, RatioQuantity):
        return (_quantity_problems(measurement, quantity.numerator, subject, nodes, metrics, True)
                + _quantity_problems(measurement, quantity.denominator, subject, nodes, metrics, True))
    return []


def reference_problems(plan: PlanDraft, metrics: dict[str, dict], *,
                       max_depth: int | None = None, max_labels: int | None = None) -> list[str]:
    """Everything in `plan` that does not resolve. Empty when the plan is consistent."""
    problems: list[str] = []
    seen: set[str] = set()
    duplicates: set[str] = set()

    def walk(items: list[DraftLabel]) -> None:
        for item in items:
            key = item.name.strip().lower()
            if key in seen:
                duplicates.add(item.name)
            seen.add(key)
            walk(item.children)

    walk(plan.labels)
    if duplicates:
        problems.append(f"Label names must be unique in the whole tree: {', '.join(sorted(duplicates))}.")
    if max_depth is not None and _depth(plan.labels) > max_depth:
        problems.append(f"The label tree is deeper than {max_depth} levels.")
    if max_labels is not None and _count(plan.labels) > max_labels:
        problems.append(f"The label tree has more than {max_labels} labels.")

    nodes = _index(plan.labels)
    names: set[str] = set()
    for measurement in plan.measurements:
        if measurement.name.strip().lower() in names:
            problems.append(f"Two measurements are called '{measurement.name}'.")
        names.add(measurement.name.strip().lower())
        subject = nodes.get(measurement.subject.strip().lower())
        if subject is None:
            problems.append(f"'{measurement.name}': subject '{measurement.subject}' is not in labels.")
        problems.extend(_quantity_problems(measurement, measurement.quantity, subject, nodes, metrics, False))
        if measurement.aggregate == "share" and not isinstance(measurement.quantity, AttributeQuantity):
            problems.append(f"'{measurement.name}': 'share' needs an attribute quantity.")
    return problems


# -- Status and compilation ----------------------------------------------------------

def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
    # Not a digit first, nor a prefix the export reserves (meta_, attr_, rel_): no
    # numeric suffix would ever make such a key free.
    if not slug or not slug[0].isalpha() or slug.startswith(derived._RESERVED_PREFIXES):
        slug = f"m_{slug}"
    return slug


def _unique_key(name: str, taken: set[str]) -> str:
    base = _slug(name)
    key, suffix = base, 2
    while key in taken or derived.check_key_available(key, ()):
        key = f"{base}_{suffix}"
        suffix += 1
    taken.add(key)
    return key


def _operand(quantity, subject: _Node, nodes: dict[str, _Node]) -> dict:
    """One side of a formula, with labels by name (see CompiledDerivedMetric)."""
    if isinstance(quantity, MetricQuantity):
        return {"type": "metric", "metric": quantity.metric}
    child = nodes[quantity.label.strip().lower()]
    scope = "children" if child.ancestors and child.ancestors[0] == subject.label.name.strip().lower() \
        else "descendants"
    return {"type": "rollup", "scope": scope, "agg": "count", "label_names": [child.label.name]}


def _with_label_ids(expression: dict, ids: dict[str, int]) -> dict:
    """The expression with label names swapped for (made-up) ids, to run the unit check."""
    if expression.get("type") == "rollup":
        swapped = {k: v for k, v in expression.items() if k != "label_names"}
        swapped["label_ids"] = [ids[name.strip().lower()] for name in expression["label_names"]]
        return swapped
    if expression.get("type") == "binary":
        return {**expression, "left": _with_label_ids(expression["left"], ids),
                "right": _with_label_ids(expression["right"], ids)}
    return expression


def _metric_keys(quantity) -> list[str]:
    if isinstance(quantity, MetricQuantity):
        return [quantity.metric]
    if isinstance(quantity, RatioQuantity):
        return _metric_keys(quantity.numerator) + _metric_keys(quantity.denominator)
    return []


def check(plan: PlanDraft, metadata_types: Mapping[str, str],
          metrics: dict[str, dict] | None = None) -> list[MeasurementCheck]:
    """Status, notes and compiled form of each measurement, in order.

    ``metadata_types`` maps each image-metadata key the data has to its value type. Only a
    category or a yes/no value can be a grouping, as the quantification summary insists.
    """
    metrics = metrics or _catalog()
    nodes = _index(plan.labels)
    label_ids = {name: index + 1 for index, name in enumerate(nodes)}
    metadata = {key.strip().lower(): value_type for key, value_type in metadata_types.items()}
    taken: set[str] = set()
    results: list[MeasurementCheck] = []

    for measurement in plan.measurements:
        subject = nodes.get(measurement.subject.strip().lower())
        problems = reference_problems(PlanDraft(measurements=[measurement], labels=plan.labels), metrics)
        if subject is None or problems:
            results.append(MeasurementCheck(status="not_supported", problems=problems or ["Unknown subject."]))
            continue

        notes: list[str] = []
        missing: list[str] = []
        ungroupable: list[str] = []
        for key in measurement.group_by:
            attribute = next(filter(None, (_find_attribute(node, key)
                                           for node in [subject, *(nodes[a] for a in subject.ancestors)])), None)
            value_type = attribute.value_type if attribute else metadata.get(key.strip().lower())
            if value_type is None:
                missing.append(key)
            elif value_type not in GROUPABLE_TYPES:
                kind = "attribute" if attribute else "metadata column"
                ungroupable.append(f"'{key}' is a {value_type} {kind}, which has too many distinct values "
                                   f"to group by. Group by a category or a yes/no value instead.")
        if ungroupable:
            results.append(MeasurementCheck(status="not_supported", problems=ungroupable))
            continue

        quantity = measurement.quantity
        compiled = CompiledMeasurement(metrics=sorted(set(_metric_keys(quantity))))
        if isinstance(quantity, AttributeQuantity):
            notes.append("Annotators record it on each object; the summary shows it per value.")
        if isinstance(quantity, (CountQuantity, RatioQuantity)):
            expression = (_operand(quantity, subject, nodes) if isinstance(quantity, CountQuantity) else
                          {"type": "binary", "op": "/",
                           "left": _operand(quantity.numerator, subject, nodes),
                           "right": _operand(quantity.denominator, subject, nodes)})
            definition = CompiledDerivedMetric(
                key=_unique_key(measurement.name, taken), name=measurement.name[:128],
                description=measurement.rationale[:1024], label_names=[subject.label.name],
                expression=expression)
            resolved, _ = derived.resolve_definitions(
                [(None, derived.DerivedMetricDefinition(
                    key=definition.key, name=definition.name, description=definition.description,
                    label_ids=[label_ids[subject.label.name.strip().lower()]],
                    expression=_with_label_ids(expression, label_ids)))],
                set(label_ids.values()))
            if resolved[0].problems:
                results.append(MeasurementCheck(status="not_supported", problems=list(resolved[0].problems)))
                continue
            compiled.derived.append(definition)

        if any(metrics[key].get("unit_kind") in _SCALED_UNIT_KINDS for key in compiled.metrics):
            notes.append("In pixels unless the images have a scale (see the calibration step).")

        results.append(MeasurementCheck(
            status="needs_metadata" if missing else "available",
            missing_metadata=missing, notes=notes, compiled=compiled))
    return results


# -- The LLM call --------------------------------------------------------------------

def _context_message(request: AnnotationPlanRequest, metrics: dict[str, dict]) -> str:
    lines = [f"Description and goal:\n{request.description.strip()}", ""]
    if request.dataset_type:
        lines.append(f"Kind of data: {request.dataset_type}")
    if request.metadata:
        lines.append("Image metadata columns (name, type, example values):")
        for column in request.metadata:
            samples = ", ".join(sample[:60] for sample in column.samples)
            lines.append(f"- {column.key} ({column.value_type}): {samples}")
    else:
        lines.append("Image metadata columns: none yet.")
    lines.append("")
    lines.append("Metric catalog (key: name, unit kind -- description):")
    for key, metric in metrics.items():
        if key == "n_children":
            continue  # a `count` quantity says the same, scoped to one label
        lines.append(f"- {key}: {metric['name']}, {metric['unit_kind']} -- {metric['description']}")
    if request.existing_labels and request.existing_labels.labels:
        lines.append("")
        lines.append("Labels the user already has (keep and extend):")
        lines.append(request.existing_labels.model_dump_json(exclude_defaults=True))
    lines.append("")
    lines.append(f"Constraints: label tree at most {request.max_depth} levels deep and "
                 f"{request.max_labels} labels in total.")
    return "\n".join(lines)


def _plan(config: LlmConfig, db: Session, username: str | None, feature: str,
          request: AnnotationPlanRequest, messages: list[dict]) -> AnnotationPlanResponse:
    metrics = _catalog()
    plan = llm.structured(
        config, db, username=username, feature=feature, prompt=PROMPT, response_model=PlanDraft,
        messages=messages, dataset_id=request.dataset_id, model=request.model,
        context={"metrics": metrics, "max_depth": request.max_depth, "max_labels": request.max_labels})
    return AnnotationPlanResponse(
        plan=plan, checks=check(plan, {column.key: column.value_type for column in request.metadata}, metrics))


def propose(config: LlmConfig, db: Session, username: str | None,
            request: AnnotationPlanRequest) -> AnnotationPlanResponse:
    message = _context_message(request, _catalog())
    return _plan(config, db, username, "annotation_plan.propose", request,
                 [{"role": "user", "content": message}])


def refine(config: LlmConfig, db: Session, username: str | None,
           request: AnnotationPlanRefineRequest) -> AnnotationPlanResponse:
    message = (
        _context_message(request, _catalog())
        + "\n\nThe current proposal (JSON):\n" + request.current_plan.model_dump_json(exclude_defaults=True)
        + f"\n\nRevise it according to this instruction:\n{request.message.strip()}\n"
        + "Return the full revised proposal."
    )
    return _plan(config, db, username, "annotation_plan.refine", request,
                 [{"role": "user", "content": message}])
