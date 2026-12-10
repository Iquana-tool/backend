"""LLM-assisted label-space generation.

The call goes through `app.services.llm`, which picks the key (personal, organisation
or instance), validates the answer as a :class:`LabelSpaceDraft` and logs the call.
The instance's key still defaults to the environment (see ``config.py`` / ``.env``):

    LABEL_SPACE_LLM_MODEL     LiteLLM model id, default ``anthropic/claude-opus-4-8``.
    LABEL_SPACE_LLM_API_KEY   API key for the matching provider.
    LABEL_SPACE_LLM_API_BASE  Optional base URL (self-hosted / Azure / Ollama).
"""
from __future__ import annotations

from logging import getLogger

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.schemas.label_space import DraftLabel, LabelSpaceDraft
from app.services import llm
from app.services.credentials import LlmConfig

logger = getLogger(__name__)

#: How a label space is organised. Shared with the annotation-plan assistant.
LABEL_RULES = """- Nesting means PART OF, never "kind of". A child label must be a part or component of
  its parent: "Nucleus" under "Cell" means a nucleus is part of a cell. If you cannot say
  "an X is part of a Y", X must not be nested under Y.
- A label is what the OUTLINE is. Anything that would not change the outline is an
  ATTRIBUTE of the object, not a label: species, brand, model, colour category, health
  status, bleached yes/no. "Acropora" is a kind of coral, so the label is "Coral Fragment"
  and "Acropora" is a value of its categorical attribute "species". Never express "is a
  kind of" as a label, neither nested nor as a sibling.
- Put attributes on the label whose objects they describe. Use `categorical` with the
  values as `options` for kinds (species), `boolean` for yes/no questions, `number` with a
  unit for a quantity a person reads off the object. Do not add attributes that are
  measured from the outline or pixels (area, size, mean colour); the system computes those.
- Whole objects go at the top level; their components go underneath them.
- Sibling labels must be mutually exclusive: one object is one of them, never two.
- Every label name MUST be unique across the ENTIRE hierarchy (not just among its siblings).
  The target system requires dataset-wide unique names. If two parents would share a part
  name, qualify it (e.g. "Car Wheel" vs "Truck Wheel").
- Use concise, Title Case names a domain expert would recognise.
- Do not exceed the requested maximum depth or total label count.
- Do not invent a "Background" label unless the user explicitly asks for one.
- Add a short `description` to each label explaining what it covers."""

_SYSTEM_PROMPT = (
    """You are an expert in annotation schemas for image segmentation.
Given a plain-language description of what a user wants to segment, design a clear
label space organised by physical containment.

Rules:
"""
    + LABEL_RULES
    + "\nReturn only the structured hierarchy."
)

PROMPT = llm.Prompt(name="label_space", system=_SYSTEM_PROMPT)

PROMPT = llm.Prompt(name="label_space", system=_SYSTEM_PROMPT)


def _count(labels: list[DraftLabel]) -> int:
    return sum(1 + _count(child.children) for child in labels) if labels else 0


def _depth(labels: list[DraftLabel], current: int = 1) -> int:
    best = 0 if not labels else current
    for label in labels:
        if label.children:
            best = max(best, _depth(label.children, current + 1))
    return best


class LabelSpaceService:
    """Generates and refines draft label hierarchies via an LLM."""

    def _create(self, config: LlmConfig, db: Session, *, username: str | None, feature: str,
                user_message: str, dataset_id: int | None, model: str | None,
                max_depth: int, max_labels: int) -> LabelSpaceDraft:
        draft = llm.structured(
            config, db, username=username, feature=feature, prompt=PROMPT,
            response_model=LabelSpaceDraft, messages=[{"role": "user", "content": user_message}],
            dataset_id=dataset_id, model=model)
        return self._validate(draft, max_depth, max_labels)

    @staticmethod
    def _validate(draft: LabelSpaceDraft, max_depth: int, max_labels: int) -> LabelSpaceDraft:
        if not draft.labels:
            raise HTTPException(status_code=422, detail="The model returned an empty label space.")
        if _count(draft.labels) > max_labels:
            raise HTTPException(
                status_code=422,
                detail=f"Generated {_count(draft.labels)} labels, exceeding the limit of {max_labels}.",
            )
        if _depth(draft.labels) > max_depth:
            raise HTTPException(
                status_code=422,
                detail=f"Generated hierarchy is deeper than the allowed {max_depth} levels.",
            )
        # Enforce dataset-wide unique names (the persistence layer requires it).
        seen: set[str] = set()
        duplicates: set[str] = set()

        def walk(labels: list[DraftLabel]) -> None:
            for label in labels:
                key = label.name.strip().lower()
                if key in seen:
                    duplicates.add(label.name)
                seen.add(key)
                walk(label.children)

        walk(draft.labels)
        if duplicates:
            raise HTTPException(
                status_code=422,
                detail=f"The model produced duplicate label names: {', '.join(sorted(duplicates))}.",
            )
        return draft

    def generate(self, config: LlmConfig, db: Session, *, username: str | None, description: str,
                 max_depth: int, max_labels: int, dataset_id: int | None = None,
                 model: str | None = None) -> LabelSpaceDraft:
        user = (
            f"Description of what to segment:\n{description}\n\n"
            f"Constraints: maximum depth {max_depth}, maximum {max_labels} labels total."
        )
        return self._create(config, db, username=username, feature="label_space.generate",
                            user_message=user, dataset_id=dataset_id, model=model,
                            max_depth=max_depth, max_labels=max_labels)

    def refine(
        self,
        config: LlmConfig,
        db: Session,
        *,
        username: str | None,
        current_draft: LabelSpaceDraft,
        message: str,
        description: str | None,
        max_depth: int,
        max_labels: int,
        dataset_id: int | None = None,
        model: str | None = None,
    ) -> LabelSpaceDraft:
        context = f"Original description:\n{description}\n\n" if description else ""
        user = (
            f"{context}Here is the current draft label space (JSON):\n"
            f"{current_draft.model_dump_json(indent=2)}\n\n"
            f"Revise it according to this instruction:\n{message}\n\n"
            f"Constraints: maximum depth {max_depth}, maximum {max_labels} labels total. "
            f"Return the full revised hierarchy."
        )
        return self._create(config, db, username=username, feature="label_space.refine",
                            user_message=user, dataset_id=dataset_id, model=model,
                            max_depth=max_depth, max_labels=max_labels)
