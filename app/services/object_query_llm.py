"""From a sentence to an object query: *coral fragments of species Acropora palmata with at
least 50 polyps*.

An LLM reads the sentence together with the dataset's vocabulary -- labels, attributes
and their values, image-metadata keys, measurements, derived measurements, relationship
names -- and answers with a draft that names everything **by name**
(:class:`ObjectQueryDraft`). A validator checks every name and value against that
vocabulary; a wrong one goes back to the model as an error and it tries again (the
pattern of ``app.services.annotation_plan``). Code then maps the names to ids and builds
a real :class:`~app.services.object_query.ObjectQuery`, which runs like any other.

The model never sees an image or an object, only names and a few example values. What
the sentence asks for and the query cannot say (or a species the dataset does not have)
comes back as a note instead of being dropped or swapped for something close.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, model_validator
from sqlalchemy.orm import Session

from app.database.labels import Labels
from app.services import llm
from app.services.credentials import LlmConfig
from app.services.database_access import derived_metrics as derived_db
from app.services.database_access import image_metadata as metadata_db
from app.services.database_access import scene_graph as graph_db
from app.services.metadata_types import ORDERED_TYPES, MetadataValueType
from app.services.object_query import (
    ChildCount,
    Condition,
    ObjectQuery,
    Op,
    RelatedCondition,
    scale_status,
)

FEATURE = "object_query.translate"
STATUS_PHASES = ("overall", "calibrate", "annotate", "review")
MAX_TEXT = 1000
#: Example values per metadata key the model sees; attribute vocabularies go in whole.
_SAMPLE_VALUES = 12


# -- What the LLM answers -------------------------------------------------------------

class DraftCondition(BaseModel):
    """One condition, naming its subject the way the vocabulary lists it."""
    kind: Literal["attribute", "metadata", "metric", "derived", "child_count", "image_status"]
    name: str = Field(..., description="Attribute name, metadata key, metric key, derived metric key, "
                                        "for child_count the label of the children ('any' for any label), "
                                        "for image_status the phase: overall, calibrate, annotate or review.")
    component: int = Field(0, ge=0, description="Only for multi-component metrics, e.g. 0 = L* of mean_color_lab.")
    op: Op
    value: str | float | bool | None = None
    values: list[str | float | bool] = Field(default_factory=list, description="Only for op 'in'.")


class DraftRelated(BaseModel):
    type: str = Field(..., description="A relationship name from the vocabulary.")
    direction: Literal["out", "in", "any"] = "out"
    other_label: str | None = Field(None, description="Label of the object at the other end, if the sentence says.")
    negate: bool = False


class ObjectQueryDraft(BaseModel):
    labels: list[str] = Field(default_factory=list,
                              description="Labels of the objects to show. Empty = show images: those that "
                                          "hold an object meeting the object conditions, if there are any.")
    conditions: list[DraftCondition] = Field(default_factory=list, max_length=12)
    related: list[DraftRelated] = Field(default_factory=list, max_length=6)
    reviewed_only: bool = Field(False, description="Only objects someone approved in review.")
    paraphrase: str = Field(..., max_length=300,
                            description="The query in one plain line, e.g. 'Coral fragments with species = "
                                        "Acropora palmata and at least 50 Polyp children'.")
    not_expressible: list[str] = Field(default_factory=list, max_length=5,
                                       description="What the request asks for that this query cannot say, "
                                                   "each with the reason.")

    @model_validator(mode="after")
    def _references_resolve(self, info: ValidationInfo) -> "ObjectQueryDraft":
        """Every name and value must exist in the dataset's vocabulary.

        Runs only with a validation context (the LLM call passes one), so a failure here
        is sent back to the model, which tries again.
        """
        vocabulary = (info.context or {}).get("vocabulary")
        if vocabulary is not None:
            problems = draft_problems(self, vocabulary)
            if problems:
                raise ValueError(
                    "Fix these: " + "; ".join(problems) + ". Use names and values exactly as listed. "
                    "If the request names something the dataset does not have, leave that "
                    "condition out and say so in not_expressible instead of picking something similar.")
        return self


# -- The dataset's vocabulary -----------------------------------------------------------

@dataclass
class Vocabulary:
    """What a query on this dataset can name, keyed by lower-case name."""
    labels: dict[str, dict] = field(default_factory=dict)
    attributes: dict[str, dict] = field(default_factory=dict)
    metadata: dict[str, dict] = field(default_factory=dict)
    metrics: dict[str, dict] = field(default_factory=dict)
    derived: dict[str, dict] = field(default_factory=dict)
    relationships: dict[str, dict] = field(default_factory=dict)
    display_unit: str = "px"


def vocabulary(db: Session, dataset_id: int) -> Vocabulary:
    from iquana_toolbox.quantification import list_metrics

    labels = db.query(Labels).filter(Labels.dataset_id == dataset_id).order_by(Labels.id).all()
    names = {label.id: label.name for label in labels}
    vocab = Vocabulary(display_unit=scale_status(db, dataset_id, ObjectQuery())["display_unit"])
    for label in labels:
        vocab.labels[label.name.lower()] = {"id": label.id, "name": label.name,
                                            "parent": names.get(label.parent_id)}
    for definition in graph_db.list_attributes(db, dataset_id):
        data = definition.to_dict()
        vocab.attributes[data["name"].lower()] = {
            "name": data["name"], "value_type": data["value_type"], "unit": data["unit"],
            "options": [o["value"] if isinstance(o, dict) else str(o) for o in data["options"]],
            "labels": [names[i] for i in data["label_ids"] if i in names],
        }
    for facet in metadata_db.get_dataset_facets(db, dataset_id):
        vocab.metadata[facet["key"].lower()] = {
            "key": facet["key"], "value_type": facet.get("value_type", "categorical"),
            "unit": facet.get("unit"), "values": [str(v["value"]) for v in facet.get("values", [])],
        }
    for metric in list_metrics():
        if metric["key"] != "n_children":   # a child count says the same, per label
            vocab.metrics[metric["key"]] = metric
    for item in derived_db.list_serialized(db, dataset_id):
        if not item.get("problems"):
            vocab.derived[item["key"].lower()] = item
    for rel in graph_db.list_relationship_types(db, dataset_id):
        vocab.relationships[rel.name.lower()] = {"name": rel.name, "symmetric": bool(rel.symmetric)}
    return vocab


# -- Checking and compiling ---------------------------------------------------------------

def _known(kind: str, names) -> str:
    listed = ", ".join(sorted(names)[:30])
    return f"known {kind}: {listed}" if listed else f"this dataset has no {kind}"


def _canonical_value(value, choices: list[str]):
    """``value`` spelled as in ``choices`` (case-insensitive), or None when it is not one."""
    for choice in choices:
        if str(value).strip().lower() == choice.lower():
            return choice
    return None


def _subject_type(condition: DraftCondition, vocab: Vocabulary) -> tuple[str | None, list[str], str | None]:
    """``(value type, closed vocabulary or [], problem)`` of the condition's subject."""
    key = condition.name.strip().lower()
    if condition.kind == "attribute":
        attribute = vocab.attributes.get(key)
        if attribute is None:
            return None, [], f"no attribute '{condition.name}' ({_known('attributes', (a['name'] for a in vocab.attributes.values()))})"
        closed = attribute["options"] if attribute["value_type"] == MetadataValueType.CATEGORICAL.value else []
        return attribute["value_type"], closed, None
    if condition.kind == "metadata":
        meta = vocab.metadata.get(key)
        if meta is None:
            return None, [], f"no metadata key '{condition.name}' ({_known('metadata keys', (m['key'] for m in vocab.metadata.values()))})"
        closed = meta["values"] if meta["value_type"] == MetadataValueType.CATEGORICAL.value else []
        return meta["value_type"], closed, None
    if condition.kind == "metric":
        metric = vocab.metrics.get(condition.name.strip())
        if metric is None:
            return None, [], f"no metric '{condition.name}' ({_known('metrics', vocab.metrics)})"
        if condition.component >= (metric.get("value_dim") or 1):
            return None, [], f"metric '{metric['key']}' has no component {condition.component}"
        return "number", [], None
    if condition.kind == "derived":
        if key not in vocab.derived:
            return None, [], f"no derived metric '{condition.name}' ({_known('derived metrics', (d['key'] for d in vocab.derived.values()))})"
        return "number", [], None
    if condition.kind == "image_status":
        from app.services import image_status as status_service
        if key not in STATUS_PHASES:
            return None, [], f"no status phase '{condition.name}' (phases: {', '.join(STATUS_PHASES)})"
        states = list(status_service.OVERALL_STATES if key == "overall" else status_service.states_for_phase(key))
        return "categorical", states, None
    if key not in ("any", "") and key not in vocab.labels:
        return None, [], f"no label '{condition.name}' for child_count ({_known('labels', (l['name'] for l in vocab.labels.values()))})"
    return "number", [], None


def _condition_problems(condition: DraftCondition, vocab: Vocabulary) -> list[str]:
    value_type, closed, problem = _subject_type(condition, vocab)
    if problem:
        return [problem]
    where = f"{condition.kind} '{condition.name}'"
    if condition.kind == "image_status" and condition.op not in ("eq", "ne", "in"):
        return [f"{where}: a status takes eq, ne or in"]
    if condition.op == "cannot_tell" and condition.kind != "attribute":
        return [f"{where}: 'cannot_tell' is for attributes only"]
    if condition.op in ("lt", "lte", "gt", "gte") and condition.kind in ("attribute", "metadata") \
            and MetadataValueType(value_type) not in ORDERED_TYPES:
        return [f"{where} is {value_type}: '{condition.op}' needs a number, date or yes/no"]
    if condition.kind in ("metric", "derived", "child_count") and condition.op in ("in", "cannot_tell"):
        return [f"{where}: '{condition.op}' does not apply to a number"]
    if condition.kind == "child_count" and condition.op in ("set", "not_set"):
        return [f"{where}: a count is always set; use eq 0 for none"]
    if condition.op in ("set", "not_set", "cannot_tell"):
        return []
    given = condition.values if condition.op == "in" else [condition.value]
    if not given or any(v is None or v == "" for v in given):
        return [f"{where}: '{condition.op}' needs a value"]
    problems = []
    for value in given:
        if value_type == "number":
            try:
                float(value)
            except (TypeError, ValueError):
                problems.append(f"{where}: '{value}' is not a number")
        elif closed and _canonical_value(value, closed) is None:
            problems.append(f"'{value}' is not a value of {where} (values: {', '.join(closed[:30])})")
    return problems


def draft_problems(draft: ObjectQueryDraft, vocab: Vocabulary) -> list[str]:
    problems = []
    for name in draft.labels:
        if name.strip().lower() not in vocab.labels:
            problems.append(f"no label '{name}' ({_known('labels', (l['name'] for l in vocab.labels.values()))})")
    for condition in draft.conditions:
        problems.extend(_condition_problems(condition, vocab))
    for related in draft.related:
        if related.type.strip().lower() not in vocab.relationships:
            problems.append(f"no relationship '{related.type}' "
                            f"({_known('relationships', (r['name'] for r in vocab.relationships.values()))})")
        if related.other_label and related.other_label.strip().lower() not in vocab.labels:
            problems.append(f"no label '{related.other_label}' for relationship '{related.type}'")
    return problems


def _compile_condition(condition: DraftCondition, vocab: Vocabulary) -> Condition:
    key = condition.name.strip().lower()
    value_type, closed, _ = _subject_type(condition, vocab)

    def typed(value):
        if value_type == "number" and not isinstance(value, bool):
            return float(value)
        if closed:
            return _canonical_value(value, closed)
        return value

    fields: dict = {"op": condition.op}
    if condition.kind == "attribute":
        fields["attribute"] = vocab.attributes[key]["name"]
    elif condition.kind == "metadata":
        fields["metadata"] = vocab.metadata[key]["key"]
    elif condition.kind == "metric":
        fields["metric"] = condition.name.strip()
        if condition.component:
            fields["component"] = condition.component
    elif condition.kind == "derived":
        fields["derived"] = vocab.derived[key]["key"]
    elif condition.kind == "image_status":
        fields["image_status"] = key
    else:
        ids = [] if key in ("any", "") else [vocab.labels[key]["id"]]
        fields["child_count"] = ChildCount(label_ids=ids)
    if condition.op == "in":
        fields["values"] = [typed(v) for v in condition.values]
    elif condition.op not in ("set", "not_set", "cannot_tell"):
        fields["value"] = typed(condition.value)
    return Condition(**fields)


def compile_draft(draft: ObjectQueryDraft, vocab: Vocabulary) -> ObjectQuery:
    """The checked draft as a real query, names replaced by ids and canonical spellings.

    :raises ValueError: if the draft still has problems (it was not checked).
    """
    problems = draft_problems(draft, vocab)
    if problems:
        raise ValueError("; ".join(problems))
    return ObjectQuery(
        label_ids=[vocab.labels[name.strip().lower()]["id"] for name in draft.labels],
        where=[_compile_condition(c, vocab) for c in draft.conditions],
        related=[RelatedCondition(
            type=vocab.relationships[r.type.strip().lower()]["name"], direction=r.direction,
            label_id=vocab.labels[r.other_label.strip().lower()]["id"] if r.other_label else None,
            negate=r.negate) for r in draft.related],
        exclude_unreviewed=draft.reviewed_only,
    )


# -- The LLM call --------------------------------------------------------------------

PROMPT = llm.Prompt(name="object_query", system="""\
You turn a researcher's request for objects in an image dataset into a structured query.

Objects are annotated outlines with a label (e.g. Coral Fragment). Labels form a tree: a
child label's objects lie inside an object of the parent label (a Polyp inside a Coral
Fragment). Objects can carry attributes (e.g. species), their images carry metadata
(e.g. site), IQUANA measures each object (metrics such as area), a dataset can define
derived metrics (e.g. polyp density), and objects can be related by named relationships.

Rules:
- Use only the names and values listed in the vocabulary, spelled as listed.
- "labels" are the objects to return. "with at least 50 polyps" is a child_count
  condition on the returned objects, with name = the child label and op gte, value 50.
- A plain word for an attribute value ("Acropora palmata fragments") is an attribute
  condition, not a label, when the vocabulary has it as an attribute value.
- Measurements are in the dataset's display unit given below (areas in unit², lengths in
  unit). Convert a number the user gives in another physical unit. If the display unit is
  px and the user gives a physical unit, do not guess a conversion: put it in
  not_expressible.
- Never replace something the dataset does not have (a species, label or key) with
  something similar. Leave that condition out and explain it in not_expressible.
- Ranges become two conditions (gte and lte).
- Objects or images: set labels when the request asks for objects ("coral fragments
  with ..."). Leave labels empty when it asks for images or scans ("images with
  Acropora palmata", "calibrated images from site Flat"); object conditions then
  select the images that hold such an object.
- Workflow status of the image is an image_status condition: name is the phase
  (calibrate = calibrated, annotate = annotated / fully annotated, review = reviewed,
  overall = all three), value is the state: not_started, in_progress, finished; review
  can also be blocked (nothing annotated to review). "Calibrated and fully annotated" is
  two conditions: calibrate eq finished and annotate eq finished.
- reviewed_only means objects that someone approved; set it only when asked for.
- If a current query is given, change it as the request says; if the request is a new
  question, replace it.
- paraphrase: the resulting query in one plain line, as the user would say it.
""")


def _as_draft_json(query: ObjectQuery, vocab: Vocabulary) -> str:
    """A query as the model would have written it: by names, not ids."""
    import json

    by_id = {l["id"]: l["name"] for l in vocab.labels.values()}
    conditions = []
    for c in query.where:
        if c.image_status is not None:
            kind, name = "image_status", c.image_status
        elif c.child_count is not None:
            kind, name = "child_count", " or ".join(by_id.get(i, str(i)) for i in c.child_count.label_ids) or "any"
        else:
            kind = next(k for k in ("attribute", "metadata", "metric", "derived") if getattr(c, k) is not None)
            name = getattr(c, kind)
        entry = {"kind": kind, "name": name, "op": c.op}
        if c.component:
            entry["component"] = c.component
        if c.op == "in":
            entry["values"] = c.values
        elif c.value is not None:
            entry["value"] = c.value
        conditions.append(entry)
    return json.dumps({
        "labels": [by_id.get(i, str(i)) for i in query.label_ids],
        "conditions": conditions,
        "related": [{"type": r.type, "direction": r.direction, "negate": r.negate,
                     "other_label": by_id.get(r.label_id) if r.label_id else None} for r in query.related],
        "reviewed_only": query.exclude_unreviewed,
    })


def _context_message(text: str, vocab: Vocabulary, current: ObjectQuery | None) -> str:
    lines = ["Vocabulary of this dataset.", "", "Labels (name, inside which parent):"]
    lines += [f"- {l['name']}" + (f" (inside {l['parent']})" if l["parent"] else "")
              for l in vocab.labels.values()] or ["- none"]
    lines += ["", "Attributes (name, type, values, on labels):"]
    for a in vocab.attributes.values():
        values = f": {', '.join(a['options'])}" if a["options"] else ""
        on = f" [on {', '.join(a['labels'])}]" if a["labels"] else ""
        unit = f" in {a['unit']}" if a["unit"] else ""
        lines.append(f"- {a['name']} ({a['value_type']}{unit}){values}{on}")
    if not vocab.attributes:
        lines.append("- none")
    lines += ["", "Image metadata keys (key, type, some values):"]
    for m in vocab.metadata.values():
        values = ", ".join(m["values"][:_SAMPLE_VALUES])
        more = ", ..." if len(m["values"]) > _SAMPLE_VALUES else ""
        unit = f" in {m['unit']}" if m["unit"] else ""
        lines.append(f"- {m['key']} ({m['value_type']}{unit}): {values}{more}")
    if not vocab.metadata:
        lines.append("- none")
    lines += ["", f"Metrics (key: name, unit kind; display unit {vocab.display_unit}):"]
    for key, metric in vocab.metrics.items():
        components = ""
        if (metric.get("value_dim") or 1) > 1 and metric.get("components"):
            names = [c.get("name", c.get("key")) if isinstance(c, dict) else str(c) for c in metric["components"]]
            components = f", components {', '.join(f'{i}={n}' for i, n in enumerate(names))}"
        lines.append(f"- {key}: {metric['name']}, {metric['unit_kind']}{components}")
    lines += ["", "Derived metrics (key: name -- description):"]
    lines += [f"- {d['key']}: {d['name']}" + (f" -- {d['description']}" if d.get("description") else "")
              for d in vocab.derived.values()] or ["- none"]
    lines += ["", "Image status phases: overall, calibrate, annotate, review; "
                  "states: not_started, in_progress, finished (review also blocked)."]
    lines += ["", "Relationships:"]
    lines += [f"- {r['name']}" + (" (symmetric)" if r["symmetric"] else "")
              for r in vocab.relationships.values()] or ["- none"]
    if current is not None and (current.label_ids or current.where or current.related):
        lines += ["", "Current query (in the answer's own shape):", _as_draft_json(current, vocab)]
    lines += ["", f"Request: {text.strip()}"]
    return "\n".join(lines)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT)
    current: ObjectQuery | None = None
    model: str | None = Field(None, description="Optional override of the configured LLM model.")


class TranslateResponse(BaseModel):
    query: ObjectQuery
    paraphrase: str
    notes: list[str]


def translate(config: LlmConfig, db: Session, username: str | None, dataset_id: int,
              request: TranslateRequest) -> TranslateResponse:
    vocab = vocabulary(db, dataset_id)
    draft = llm.structured(
        config, db, username=username, feature=FEATURE, prompt=PROMPT,
        response_model=ObjectQueryDraft, dataset_id=dataset_id, model=request.model,
        messages=[{"role": "user", "content": _context_message(request.text, vocab, request.current)}],
        context={"vocabulary": vocab},
    )
    try:
        query = compile_draft(draft, vocab)
    except (ValueError, ValidationError) as exc:
        # Checked by the validator already; this only guards against a provider path that
        # skipped validation. Say what failed rather than run a different question.
        raise llm_answer_unusable(str(exc)) from exc
    return TranslateResponse(query=query, paraphrase=draft.paraphrase, notes=list(draft.not_expressible))


def llm_answer_unusable(detail: str):
    from fastapi import HTTPException, status
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                         detail=f"The assistant's answer did not fit this dataset: {detail}")
