"""The setup assistant: a chat that sets a dataset up from what the user tells it.

The dataset exists already, with its images, metadata and imported annotations. The
assistant reads those facts, asks what the data is and what it is for, and keeps a
**proposal** up to date: the dataset description, the measurements and the label space
(see ``app.schemas.annotation_plan``). Code adds what the LLM must not decide: whether each
measurement can be computed, which calibrations the measurements need, and which installed
models could annotate each label. Nothing reaches the dataset until the user applies it.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.database.datasets import MAX_DESCRIPTION
from app.schemas.annotation_plan import MeasurementCheck, PlanDraft


class AssistantTurn(BaseModel):
    """What the LLM answers on every turn."""
    reply: str = Field(..., min_length=1, max_length=2500,
                       description="Your message to the user. Ask at most one question.")
    description: str | None = Field(
        None, max_length=MAX_DESCRIPTION,
        description="The full, revised dataset description (what the data is, where it comes from, "
                    "what it is for) when you learned something new; null to keep it.")
    plan: PlanDraft | None = Field(
        None, description="The full current proposal once the purpose is clear; null to keep the previous one.")
    wants_image: bool = Field(False, description="True to ask the user to let you look at an image.")
    suggestions: list[str] = Field(default_factory=list, max_length=3,
                                   description="Up to 3 short replies the user may click.")


class SetupProposal(BaseModel):
    """What the conversation has settled so far. Stored on each assistant message."""
    description: str = ""
    plan: PlanDraft | None = None


class CalibrationNeed(BaseModel):
    kind: str
    label: str
    summary: str = ""
    metrics: list[str]
    #: How many of the dataset's images already have it, of how many.
    done: int = 0
    total: int = 0


class ModelProposal(BaseModel):
    label: str
    #: ``ready``: a model predicts this label; ``text_prompt``: a model segments it from its
    #: name; ``manual``: annotate by hand first (a model can be trained later).
    tier: Literal["ready", "text_prompt", "manual"]
    registry_key: str | None = None
    model_name: str | None = None
    reason: str


class AppliedState(BaseModel):
    """Which parts of the proposal the dataset already has, compared with the dataset itself.

    A part the assistant changes after it was applied no longer matches, so it reads as
    not applied again.
    """
    description: bool = False
    labels: bool = False
    #: One per measurement, in the plan's order.
    measurements: list[bool] = Field(default_factory=list)


class ProposalView(BaseModel):
    """The proposal with everything code adds to it."""
    description: str = ""
    plan: PlanDraft | None = None
    checks: list[MeasurementCheck] = Field(default_factory=list)
    calibrations: list[CalibrationNeed] = Field(default_factory=list)
    models: list[ModelProposal] = Field(default_factory=list)
    applied: AppliedState = Field(default_factory=AppliedState)


class ChecklistItem(BaseModel):
    """One part of setting a dataset up, and how far it is."""
    id: str
    title: str
    #: ``done``, ``partial``, ``todo``, ``optional`` (may stay empty) or ``unavailable``.
    status: Literal["done", "partial", "todo", "optional", "unavailable"]
    detail: str = ""


class ChatMessage(BaseModel):
    id: int
    role: Literal["user", "assistant", "event"]
    content: str
    created_at: datetime
    created_by: str | None = None
    suggestions: list[str] = Field(default_factory=list)
    wants_image: bool = False
    image_ids: list[int] = Field(default_factory=list)


class AssistantState(BaseModel):
    success: bool = True
    #: Whether the assistant can run for this caller, and if not, why.
    enabled: bool
    reason: str | None = None
    #: The LiteLLM model id that answers, and whose key pays: "personal", "organization"
    #: or "instance". Shown in the chat, so the user knows what they are talking to.
    model: str | None = None
    key_source: str | None = None
    images_allowed: bool = False
    messages: list[ChatMessage]
    proposal: ProposalView
    checklist: list[ChecklistItem] = Field(default_factory=list)


class SendMessage(BaseModel):
    #: Empty to let the assistant start the conversation.
    #: Up to 20000 characters: attached text documents arrive inside the message.
    content: str = Field("", max_length=20000)
    #: Send one or two of the dataset's images with this message (needs the dataset's opt-in).
    share_images: bool = False


class ApplyRequest(BaseModel):
    sections: list[Literal["description", "labels", "measurements"]] = Field(..., min_length=1)
    #: Indexes of the measurements to apply; null for the default (requested and computable).
    measurements: list[int] | None = None


class ApplyResult(BaseModel):
    success: bool = True
    description: bool = False
    labels_created: int = 0
    attributes_added: int = 0
    metrics_added: list[str] = Field(default_factory=list)
    derived_created: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
