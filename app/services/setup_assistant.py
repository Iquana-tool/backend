"""The setup assistant: set a dataset up by chatting about it.

Every turn sends the LLM the same three things:

1. **Facts** the server knows about the dataset: file formats and image sizes, metadata
   columns with example values, labels and attributes that came with imported annotations,
   how many images already have a scale. The LLM is told it has not seen any image unless
   one is attached.
2. **The current proposal** (description, measurements, label space).
3. **The conversation** so far.

The LLM answers with an :class:`AssistantTurn`: its reply, and the description and plan
when they changed. The plan is validated like the annotation-plan assistant's
(``app.services.annotation_plan``), so a reference to an unknown metric, label or attribute
goes back to the model for a retry.

Code then adds what the LLM must not decide (:func:`view`): the status and compiled form of
each measurement, the calibrations those measurements need, and an installed model for each
label. Applying (:func:`apply`) writes the chosen parts and never deletes anything.
"""
from __future__ import annotations

import io
import os
import time
from collections import Counter
from logging import getLogger

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.contours import Contours
from app.database.dataset_metadata_keys import DatasetMetadataKeys
from app.database.datasets import Datasets
from app.database.image_metadata import ImageMetadata
from app.database.images import Images
from app.database.labels import Labels
from app.database.llm_calls import LlmCalls
from app.database.masks import Masks
from app.database.setup_chat import ROLE_ASSISTANT, ROLE_EVENT, ROLE_USER, SetupChatMessages
from app.database.stacks import Stacks
from app.schemas.annotation_plan import PlanDraft
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.label_space import DraftLabel
from app.schemas.setup_assistant import (
    AppliedState,
    ApplyResult,
    AssistantState,
    AssistantTurn,
    CalibrationNeed,
    ChatMessage,
    ChecklistItem,
    ModelProposal,
    ProposalView,
    SetupProposal,
)
from app.services import annotation_plan, llm
from app.services import derived_metrics as derived
from app.services.annotation_plan import PLAN_RULES
from app.services.credentials import LlmConfig

logger = getLogger(__name__)

#: How many earlier messages go back to the LLM. The proposal carries what was settled.
HISTORY_LIMIT = 24
#: Longest side of an image sent to the LLM, in pixels.
IMAGE_SIDE = 768
MAX_LABELS = 30
MAX_DEPTH = 3

_SYSTEM_PROMPT = """You are the setup assistant of IQUANA, a tool for annotating and
quantifying scientific images. A user has just uploaded a dataset (images, maybe image
metadata and existing annotations) and sets it up by chatting with you. You help them
decide what to annotate and what to measure.

How to talk:
- Be brief and friendly. Ask at most ONE question per message. Use the user's language.
- In the first message: greet the user by name, say in one or two sentences what you think
  the data is, based on the facts (file formats, metadata columns and values, imported
  labels). Say clearly that you have not seen any image. Then ask them to describe the
  images or to let you look at one (set `wants_image` to true).
- Never claim to have seen an image unless one is attached to the latest user message.
- Then find out what the dataset is for: the question they want answered or the result they
  need. Not every dataset is research; a purpose like "train a model" or "count cells for
  quality control" is just as valid.
- Once the purpose is clear, propose measurements and the label space (`plan`), and say in
  your reply what you proposed and why, in a few lines. The user sees the full proposal in a
  panel next to the chat and can apply it.
- The user may correct anything at any time. Then return the corrected `plan` and/or
  `description` in full.
- Do not explain the measurement grammar to the user; use plain words.
- In this chat the user can attach: more images or OCT volumes (they go into the dataset),
  a metadata CSV (one row per image), and plain-text documents (.txt, .md), whose text you
  then receive. Ask only for those. For anything else (PDFs, spreadsheets other than CSV,
  calibration cards), ask the user to type or paste what matters.

The description:
- Keep `description` as the dataset's description: what the data is, where it comes from,
  and what it is for, in a few plain sentences. Return it in full whenever you learned
  something new; return null otherwise.

The plan:
- Return `plan` in full whenever it changes; return null to keep the current one.
- Labels the dataset already has (from imported annotations) must stay in the plan, with
  their names unchanged.
- Calibrations and models are worked out by the system from your plan; do not invent them.
  You may mention them in your reply if the user asks.

""" + PLAN_RULES

PROMPT = llm.Prompt(name="setup_assistant", system=_SYSTEM_PROMPT)


# -- Facts ------------------------------------------------------------------------

def _metadata_columns(db: Session, dataset_id: int) -> list[tuple[str, str, list[str]]]:
    keys = (db.query(DatasetMetadataKeys)
            .filter_by(dataset_id=dataset_id).order_by(DatasetMetadataKeys.key).all())
    image_ids = db.query(Images.id).filter_by(dataset_id=dataset_id).subquery()
    columns = []
    for key in keys:
        values = [value for (value,) in (
            db.query(ImageMetadata.value)
            .filter(ImageMetadata.key == key.key, ImageMetadata.image_id.in_(image_ids))
            .distinct().limit(6).all())]
        columns.append((key.key, key.value_type, values))
    return columns


def _label_tree(db: Session, dataset_id: int) -> list[DraftLabel]:
    from app.services.database_access import scene_graph as graph_db  # noqa: PLC0415 (import cycle)

    labels = db.query(Labels).filter_by(dataset_id=dataset_id).order_by(Labels.value).all()
    attributes: dict[int, list] = {}
    for definition in graph_db.list_attributes(db, dataset_id):
        for label in definition.labels or []:
            attributes.setdefault(label.id, []).append({
                "name": definition.name, "value_type": definition.value_type,
                "options": list(definition.option_values), "unit": definition.unit,
                "description": definition.description})

    def build(parent_id):
        return [DraftLabel(name=label.name, attributes=attributes.get(label.id, []), children=build(label.id))
                for label in labels if label.parent_id == parent_id]

    return build(None)


def _annotation_counts(db: Session, dataset_id: int) -> dict[str, int]:
    rows = (db.query(Labels.name, func.count(Contours.id))
            .join(Contours, Contours.label_id == Labels.id)
            .join(Masks, Masks.id == Contours.mask_id)
            .join(Images, Images.id == Masks.image_id)
            .filter(Images.dataset_id == dataset_id)
            .group_by(Labels.name).all())
    return {name: count for name, count in rows}


def facts(db: Session, dataset: Datasets) -> str:
    """What the server knows about the dataset, as the LLM reads it."""
    images = db.query(Images.file_name, Images.width, Images.height, Images.color_mode, Images.unit) \
        .filter_by(dataset_id=dataset.id).all()
    stacks = db.query(Stacks.kind, Stacks.frame_count).filter_by(dataset_id=dataset.id).all()
    lines = [f"Dataset name: {dataset.name}"]
    lines.append(f"Images: {len(images)}")
    if images:
        formats = Counter(os.path.splitext(name)[1].lower() or "(none)" for name, *_ in images)
        lines.append("File formats: " + ", ".join(f"{ext} x{count}" for ext, count in formats.most_common()))
        widths = [w for _, w, *_ in images]
        heights = [h for _, _, h, *_ in images]
        lines.append(f"Image size: {min(widths)}-{max(widths)} x {min(heights)}-{max(heights)} px")
        modes = Counter(str(mode) for *_, mode, _ in images)
        lines.append("Colour modes: " + ", ".join(f"{mode} x{count}" for mode, count in modes.most_common()))
        names = sorted(name for name, *_ in images)
        lines.append("Example file names: " + ", ".join(names[:5]))
        scaled = sum(1 for *_, unit in images if unit and unit != "px")
        lines.append(f"Images with a physical scale: {scaled} of {len(images)}")
    if stacks:
        kinds = Counter(kind for kind, _ in stacks)
        lines.append("Volumes (stacks of frames): " + ", ".join(f"{kind} x{count}" for kind, count in kinds.items()))
    columns = _metadata_columns(db, dataset.id)
    if columns:
        lines.append("Image metadata columns (name, type: example values):")
        for key, value_type, values in columns:
            lines.append(f"- {key} ({value_type}): {', '.join(value[:50] for value in values)}")
    else:
        lines.append("Image metadata: none.")
    tree = _label_tree(db, dataset.id)
    if tree:
        counts = _annotation_counts(db, dataset.id)
        lines.append("Labels already in the dataset (from imported annotations), with outline counts:")
        lines.append(", ".join(f"{name} ({count})" for name, count in counts.items()) or "no outlines yet")
        lines.append(PlanDraft(labels=tree).model_dump_json(include={"labels"}, exclude_defaults=True))
    lines.append("")
    lines.append("Metric catalog (key: name, unit kind -- description):")
    for key, metric in annotation_plan._catalog().items():
        if key != "n_children":
            lines.append(f"- {key}: {metric['name']}, {metric['unit_kind']} -- {metric['description']}")
    return "\n".join(lines)


# -- The conversation ----------------------------------------------------------------

def _messages(db: Session, dataset_id: int) -> list[SetupChatMessages]:
    return (db.query(SetupChatMessages).filter_by(dataset_id=dataset_id)
            .order_by(SetupChatMessages.id).all())


def current_proposal(db: Session, dataset: Datasets) -> SetupProposal:
    latest = (db.query(SetupChatMessages)
              .filter(SetupChatMessages.dataset_id == dataset.id, SetupChatMessages.proposal.isnot(None))
              .order_by(SetupChatMessages.id.desc()).first())
    if latest is not None:
        return SetupProposal.model_validate(latest.proposal)
    return SetupProposal(description=dataset.description or "")


def _image_parts(db: Session, dataset_id: int) -> tuple[list[dict], list[int]]:
    """One or two images of the dataset, downscaled, as message content parts."""
    from PIL import Image  # noqa: PLC0415 (heavy)

    ids = [image_id for (image_id,) in db.query(Images.id).filter_by(dataset_id=dataset_id)
           .order_by(Images.id).all()]
    if not ids:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="The dataset has no images to show.")
    chosen = sorted({ids[0], ids[len(ids) // 2]})
    parts, sent = [], []
    for image in db.query(Images).filter(Images.id.in_(chosen)).all():
        try:
            with Image.open(image.file_path) as source:
                picture = source.convert("RGB")
                picture.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
                buffer = io.BytesIO()
                picture.save(buffer, format="JPEG", quality=80)
        except OSError:
            logger.warning("Could not read image %s for the setup assistant.", image.id)
            continue
        parts.append({"type": "text", "text": f"Image file: {image.file_name} ({image.width} x {image.height} px)"})
        parts.append(llm.image_part(buffer.getvalue(), "image/jpeg"))
        sent.append(image.id)
    if not sent:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="The dataset's images could not be read.")
    return parts, sent


def _llm_messages(db: Session, dataset: Datasets, user: AuthenticatedUser, proposal: SetupProposal,
                  history: list[SetupChatMessages], new_parts: list[dict] | None) -> list[dict]:
    name = user.display_name or user.username
    intro = (f"The user's name: {name}\n\nFacts about the dataset (from the server):\n{facts(db, dataset)}"
             f"\n\nThe current proposal (JSON):\n{proposal.model_dump_json(exclude_defaults=True)}")
    messages: list[dict] = [{"role": "user", "content": intro}]
    for message in history[-HISTORY_LIMIT:]:
        if message.role == ROLE_EVENT:
            messages.append({"role": "user", "content": f"(Note from the system: {message.content})"})
        else:
            text = message.content
            if message.role == ROLE_USER and message.image_ids:
                text += f"\n(The user showed you {len(message.image_ids)} image(s) here.)"
            messages.append({"role": message.role, "content": text or "(no text)"})
    if new_parts is None:
        messages.append({"role": "user", "content": "(The user opened the chat. Start the conversation.)"})
    else:
        messages.append({"role": "user", "content": new_parts})
    return messages


def send(config: LlmConfig, db: Session, user: AuthenticatedUser, dataset: Datasets,
         content: str, share_images: bool) -> None:
    """Store the user's message (if any), ask the LLM, store its answer."""
    history = _messages(db, dataset.id)
    content = content.strip()
    if not content and not share_images and history:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The message is empty.")
    proposal = current_proposal(db, dataset)

    new_parts: list[dict] | None = None
    image_ids: list[int] = []
    if content or share_images:
        new_parts = [{"type": "text", "text": content or "Here is an image."}]
        if share_images:
            image_parts, image_ids = _image_parts(db, dataset.id)
            new_parts.extend(image_parts)

    metrics = annotation_plan._catalog()
    turn = llm.structured(
        config, db, username=user.username,
        feature="setup_assistant.turn" if history else "setup_assistant.greet",
        prompt=PROMPT, response_model=AssistantTurn, dataset_id=dataset.id,
        messages=_llm_messages(db, dataset, user, proposal, history, new_parts),
        context={"metrics": metrics, "max_depth": MAX_DEPTH, "max_labels": MAX_LABELS})

    call_id = (db.query(LlmCalls.id).filter_by(username=user.username, dataset_id=dataset.id)
               .order_by(LlmCalls.id.desc()).limit(1).scalar())
    if new_parts is not None:
        db.add(SetupChatMessages(dataset_id=dataset.id, role=ROLE_USER, content=content,
                                 image_ids=image_ids or None, created_by=user.username))
    updated = SetupProposal(description=turn.description if turn.description is not None else proposal.description,
                            plan=turn.plan if turn.plan is not None else proposal.plan)
    db.add(SetupChatMessages(dataset_id=dataset.id, role=ROLE_ASSISTANT, content=turn.reply,
                             proposal=updated.model_dump(mode="json"), suggestions=turn.suggestions or None,
                             wants_image=int(turn.wants_image), llm_call_id=call_id))
    db.commit()


# -- What code adds ----------------------------------------------------------------

def _calibrations(db: Session, dataset_id: int, metric_keys: set[str]) -> list[CalibrationNeed]:
    from app.database.image_calibrations import ImageCalibrations  # noqa: PLC0415
    from app.services.calibration.registry import all_kinds  # noqa: PLC0415

    total = db.query(func.count(Images.id)).filter_by(dataset_id=dataset_id).scalar() or 0
    needs = []
    for kind in all_kinds():
        affected = sorted(metric_keys & set(kind.stale_metric_keys))
        if not affected:
            continue
        if kind.key == "scale":
            done = (db.query(func.count(Images.id))
                    .filter(Images.dataset_id == dataset_id, Images.unit.isnot(None), Images.unit != "px").scalar())
        else:
            done = (db.query(func.count(func.distinct(ImageCalibrations.image_id)))
                    .join(Images, Images.id == ImageCalibrations.image_id)
                    .filter(Images.dataset_id == dataset_id, ImageCalibrations.kind == kind.key).scalar())
        needs.append(CalibrationNeed(kind=kind.key, label=kind.label, summary=kind.summary or "",
                                     metrics=affected, done=done or 0, total=total))
    return needs


#: Listing the catalog reads every model's metadata from MLflow (seconds). A chat asks for it
#: on every turn, while models change rarely, so it is kept for a while per dataset.
CATALOG_TTL_SECONDS = 120
_catalog_cache: dict[int, tuple[float, list]] = {}


def _model_catalog(db: Session, dataset_id: int):
    from app.services.inference.planning import model_catalog  # noqa: PLC0415 (heavy, talks to MLflow)

    cached = _catalog_cache.get(dataset_id)
    if cached is not None and time.monotonic() - cached[0] < CATALOG_TTL_SECONDS:
        return cached[1]
    try:
        models = model_catalog(db, dataset_id).models
    except Exception:  # noqa: BLE001 - no models is a valid answer when MLflow is away
        logger.exception("Could not read the model catalog for the setup assistant.")
        return []
    _catalog_cache[dataset_id] = (time.monotonic(), models)
    return models


def model_proposals(labels: list[str], options) -> list[ModelProposal]:
    """For each label: a model that predicts it, else one that segments from a text prompt, else manual.

    Pure, for testing: `options` are ``ModelOption``-like objects with ``classes``,
    ``registry_key``, ``name`` and ``input_contract.conditioning.kind``.
    """
    text_prompt = next((option for option in options
                        if getattr(getattr(getattr(option, "input_contract", None), "conditioning", None),
                                   "kind", None) == "concept_text"), None)
    proposals = []
    for label in labels:
        key = label.strip().lower()
        match = next(((option, model_class) for option in options for model_class in (option.classes or [])
                      if model_class.name.strip().lower() == key), None)
        if match:
            option, model_class = match
            proposals.append(ModelProposal(
                label=label, tier="ready", registry_key=option.registry_key, model_name=option.name,
                reason=f"Predicts the class '{model_class.name}'."))
        elif text_prompt is not None:
            proposals.append(ModelProposal(
                label=label, tier="text_prompt", registry_key=text_prompt.registry_key,
                model_name=text_prompt.name, reason=f"Segments it from the text prompt '{label}'."))
        else:
            proposals.append(ModelProposal(
                label=label, tier="manual",
                reason="No installed model knows it. Annotate some by hand, then train a model."))
    return proposals


def _flat_names(labels: list[DraftLabel]) -> list[str]:
    return [name for label in labels for name in [label.name, *_flat_names(label.children)]]


def _metadata_keys(db: Session, dataset_id: int) -> dict[str, str]:
    """The dataset's metadata keys and their value types."""
    rows = db.query(DatasetMetadataKeys.key, DatasetMetadataKeys.value_type).filter_by(dataset_id=dataset_id)
    return dict(rows.all())


def _applied(db: Session, dataset: Datasets, proposal: SetupProposal, checks) -> AppliedState:
    """What of the proposal the dataset has: compared with the dataset, not with a log."""
    from app.database.derived_metrics import DerivedMetrics  # noqa: PLC0415
    from app.database.quantification_profiles import QuantificationProfiles  # noqa: PLC0415
    from app.services.database_access import scene_graph as graph_db  # noqa: PLC0415

    state = AppliedState(description=bool(proposal.description.strip())
                         and (dataset.description or "").strip() == proposal.description.strip())
    plan = proposal.plan
    if plan is None:
        return state
    labels = {label.name.strip().lower(): label.id for label in db.query(Labels).filter_by(dataset_id=dataset.id)}
    attributes = {definition.name.strip().lower(): {label.id for label in definition.labels or []}
                  for definition in graph_db.list_attributes(db, dataset.id)}

    def has(items: list[DraftLabel]) -> bool:
        for item in items:
            label_id = labels.get(item.name.strip().lower())
            if label_id is None:
                return False
            for attribute in item.attributes:
                scope = attributes.get(attribute.name.strip().lower())
                if scope is None or (scope and label_id not in scope):
                    return False
            if not has(item.children):
                return False
        return True

    state.labels = has(plan.labels)
    profile = (db.query(QuantificationProfiles)
               .filter(QuantificationProfiles.dataset_id == dataset.id, QuantificationProfiles.is_default.is_(True))
               .first())
    metric_keys = {entry.get("metric_key") for entry in (profile.entries or [])} if profile else set()
    derived_keys = {key for (key,) in db.query(DerivedMetrics.key).filter_by(dataset_id=dataset.id).all()}
    state.measurements = [
        check.status != "not_supported"
        and set(check.compiled.metrics) <= metric_keys
        and {definition.key for definition in check.compiled.derived} <= derived_keys
        and (bool(check.compiled.metrics) or bool(check.compiled.derived) or state.labels)
        for check in checks]
    return state


def view(db: Session, dataset: Datasets, proposal: SetupProposal, *, with_models: bool = True) -> ProposalView:
    result = ProposalView(description=proposal.description, plan=proposal.plan)
    result.applied = _applied(db, dataset, proposal, [])
    if proposal.plan is None:
        return result
    result.checks = annotation_plan.check(proposal.plan, _metadata_keys(db, dataset.id))
    result.applied = _applied(db, dataset, proposal, result.checks)
    metrics = {key for check in result.checks if check.status != "not_supported" for key in check.compiled.metrics}
    result.calibrations = _calibrations(db, dataset.id, metrics)
    if with_models:
        result.models = model_proposals(_flat_names(proposal.plan.labels), _model_catalog(db, dataset.id))
    return result


def checklist(db: Session, dataset: Datasets, view_: ProposalView) -> list[ChecklistItem]:
    """How far the setup is, part by part, from the dataset itself (like the wizard's rail)."""
    from app.database.dataset_members import DatasetMembers  # noqa: PLC0415
    from app.database.dataset_model_routing_configs import DatasetModelRoutingConfigs  # noqa: PLC0415

    images = db.query(func.count(Images.id)).filter_by(dataset_id=dataset.id).scalar() or 0
    stacks = db.query(func.count(Stacks.id)).filter_by(dataset_id=dataset.id).scalar() or 0
    keys = len(_metadata_keys(db, dataset.id))
    labels = db.query(func.count(Labels.id)).filter_by(dataset_id=dataset.id).scalar() or 0
    items = [
        ChecklistItem(id="images", title="Images", status="done" if images or stacks else "todo",
                      detail=f"{images} image(s)" + (f", {stacks} volume(s)" if stacks else "")),
        ChecklistItem(id="metadata", title="Image metadata", status="done" if keys else "optional",
                      detail=f"{keys} column(s)" if keys else "None yet"),
        ChecklistItem(id="annotations", title="Existing annotations", status="unavailable",
                      detail="Import not available yet (#60)"),
        ChecklistItem(id="description", title="Description",
                      status="done" if (dataset.description or "").strip() else "todo",
                      detail="Applied" if view_.applied.description else
                      ("Proposed, not applied" if view_.description else "")),
        ChecklistItem(id="labels", title="Label space", status=(
            "done" if labels and (view_.plan is None or view_.applied.labels) else "partial" if labels else "todo"),
            detail=f"{labels} label(s)" + (" · proposal not applied" if view_.plan and not view_.applied.labels else "")),
    ]
    if view_.plan is None:
        items.append(ChecklistItem(id="measurements", title="Measurements", status="todo", detail="Not proposed yet"))
    else:
        wanted = [index for index, (m, c) in enumerate(zip(view_.plan.measurements, view_.checks))
                  if m.requested and c.status != "not_supported"]
        done = sum(1 for index in wanted if view_.applied.measurements[index])
        items.append(ChecklistItem(
            id="measurements", title="Measurements",
            status="done" if wanted and done == len(wanted) else "partial" if done else "todo",
            detail=f"{done} of {len(wanted)} applied"))
    if view_.plan is not None and not view_.calibrations:
        items.append(ChecklistItem(id="calibrations", title="Calibrations", status="done", detail="None needed"))
    elif view_.calibrations:
        complete = all(need.total and need.done == need.total for need in view_.calibrations)
        started = any(need.done for need in view_.calibrations)
        items.append(ChecklistItem(
            id="calibrations", title="Calibrations",
            status="done" if complete else "partial" if started else "todo",
            detail=", ".join(f"{need.label} {need.done}/{need.total}" for need in view_.calibrations)))
    else:
        items.append(ChecklistItem(id="calibrations", title="Calibrations", status="todo", detail="Follow the measurements"))
    routing = db.query(DatasetModelRoutingConfigs).filter_by(dataset_id=dataset.id).first()
    bindings = len(routing.bindings or []) if routing else 0
    items.append(ChecklistItem(id="models", title="Models", status="done" if bindings else "optional",
                               detail=f"{bindings} label(s) bound" if bindings else "Set up in Model orchestration"))
    members = db.query(func.count(DatasetMembers.username)).filter_by(dataset_id=dataset.id).scalar() or 0
    items.append(ChecklistItem(id="access", title="Access & roles", status="done" if members > 1 else "optional",
                               detail=f"{members} member(s)"))
    return items


def state(db: Session, dataset: Datasets, enabled: bool, reason: str | None,
          model: str | None = None, key_source: str | None = None) -> AssistantState:
    messages = [ChatMessage(id=m.id, role=m.role, content=m.content, created_at=m.created_at,
                            created_by=m.created_by, suggestions=m.suggestions or [],
                            wants_image=bool(m.wants_image), image_ids=m.image_ids or [])
                for m in _messages(db, dataset.id)]
    proposal = view(db, dataset, current_proposal(db, dataset))
    return AssistantState(enabled=enabled, reason=reason, model=model, key_source=key_source,
                          images_allowed=bool(dataset.llm_images_allowed),
                          messages=messages, proposal=proposal, checklist=checklist(db, dataset, proposal))


# -- Applying ----------------------------------------------------------------------

def _merge_labels(db: Session, dataset_id: int, labels: list[DraftLabel], result: ApplyResult) -> None:
    """Create the labels and attributes the dataset lacks; keep everything it has."""
    from app.services.database_access.labels import _attach_draft_attribute  # noqa: PLC0415

    existing = {label.name.strip().lower(): label for label in db.query(Labels).filter_by(dataset_id=dataset_id)}
    next_value = max((label.value for label in existing.values()), default=0) + 1

    def walk(items: list[DraftLabel], parent_id: int | None) -> None:
        nonlocal next_value
        for item in items:
            label = existing.get(item.name.strip().lower())
            if label is None:
                label = Labels(dataset_id=dataset_id, name=item.name.strip(), parent_id=parent_id, value=next_value)
                next_value += 1
                db.add(label)
                db.flush()
                existing[item.name.strip().lower()] = label
                result.labels_created += 1
            for attribute in item.attributes:
                _attach_draft_attribute(db, dataset_id, label, attribute)
                result.attributes_added += 1
            walk(item.children, label.id)

    walk(labels, None)


def _with_ids(expression: dict, ids: dict[str, int]) -> dict:
    return annotation_plan._with_label_ids(expression, ids)


def apply(db: Session, dataset: Datasets, username: str, sections: list[str],
          selected: list[int] | None) -> ApplyResult:
    from app.services.database_access import derived_metrics as derived_db  # noqa: PLC0415
    from app.services.database_access.quantification_profiles import get_or_create_default_profile  # noqa: PLC0415

    proposal = current_proposal(db, dataset)
    result = ApplyResult()
    if "description" in sections and proposal.description.strip():
        dataset.description = proposal.description.strip()
        result.description = True

    plan = proposal.plan
    if plan is not None and ("labels" in sections or "measurements" in sections):
        # Measurements refer to labels by name, so applying them brings their labels along.
        _merge_labels(db, dataset.id, plan.labels, result)
    db.commit()

    if plan is not None and "measurements" in sections:
        checks = annotation_plan.check(plan, _metadata_keys(db, dataset.id))
        default = [i for i, (m, c) in enumerate(zip(plan.measurements, checks))
                   if m.requested and c.status != "not_supported"]
        chosen = [i for i in (selected if selected is not None else default)
                  if 0 <= i < len(checks) and checks[i].status != "not_supported"]
        ids = {label.name.strip().lower(): label.id for label in db.query(Labels).filter_by(dataset_id=dataset.id)}

        profile = get_or_create_default_profile(db, dataset.id)
        entries = list(profile.entries or [])
        present = {entry.get("metric_key") for entry in entries}
        for index in chosen:
            for key in checks[index].compiled.metrics:
                if key not in present:
                    entries.append({"metric_key": key, "params": {}, "label_ids": None})
                    present.add(key)
                    result.metrics_added.append(key)
        profile.entries = entries
        db.commit()

        taken = {row.key for row in derived_db.list_rows(db, dataset.id)}
        for index in chosen:
            for definition in checks[index].compiled.derived:
                key = definition.key
                if key in taken:
                    result.problems.append(
                        f"{definition.name}: the dataset already has '{key}'; edit it on the Quantification page.")
                    continue
                try:
                    body = derived.DerivedMetricDefinition(
                        key=key, name=definition.name, description=definition.description,
                        label_ids=[ids[name.strip().lower()] for name in definition.label_names],
                        expression=_with_ids(definition.expression, ids))
                    derived_db.create(db, dataset.id, body, username)
                    taken.add(key)
                    result.derived_created.append(definition.name)
                except (KeyError, derived.DerivedMetricError, ValueError) as exc:
                    result.problems.append(f"{definition.name}: {exc}")

    parts = [part for part, done in (("the description", result.description),
                                     (f"{result.labels_created} new label(s)", result.labels_created),
                                     (f"{len(result.metrics_added)} metric(s)", result.metrics_added),
                                     (f"{len(result.derived_created)} formula(s)", result.derived_created)) if done]
    db.add(SetupChatMessages(dataset_id=dataset.id, role=ROLE_EVENT, created_by=username,
                             content="Applied " + (", ".join(parts) if parts else "nothing new") + "."))
    db.commit()
    return result
