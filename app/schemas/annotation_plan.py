"""Annotation preparation: from a description of the data and the goal to what to annotate.

The user describes what the data is, where it comes from and what they want to achieve.
An LLM turns that into **measurements** -- the numbers the goal needs -- and the **label
space** (labels with attributes) that has to be annotated to compute them.

A measurement is only expressed in a small grammar, so code can check it:

* ``subject``: the label whose objects are the rows;
* ``quantity``: a registry metric of the subject, a count of its child objects of one
  label, one of its attributes, or the ratio of two of the first two;
* ``group_by``: image-metadata keys or attributes to compare across;
* ``aggregate``: how the rows are summarised.

Anything the description asks for that the grammar cannot say goes to
``not_expressible``, with a reason, rather than being forced into a wrong measurement.
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from app.database.datasets import MAX_DESCRIPTION
from app.schemas.label_space import DraftLabel, LabelSpaceDraft

MAX_MEASUREMENTS = 12


# -- What the caller sends ------------------------------------------------------------

class MetadataKeyContext(BaseModel):
    """One image-metadata column, as the LLM sees it: name, type and a few values."""
    key: str = Field(..., min_length=1, max_length=64)
    value_type: str = Field("categorical", max_length=16)
    samples: list[str] = Field(default_factory=list, max_length=5)


class AnnotationPlanRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=MAX_DESCRIPTION,
                             description="What the data is, where it comes from, what the goal is.")
    metadata: list[MetadataKeyContext] = Field(default_factory=list, max_length=60)
    dataset_type: str | None = Field(None, max_length=20)
    #: Labels the user already has (a template or a copied setup): extend, do not replace.
    existing_labels: LabelSpaceDraft | None = None
    max_depth: int = Field(3, ge=1, le=5)
    max_labels: int = Field(30, ge=1, le=100)
    #: The dataset, once it exists: its organisation's key and AI tool switches apply.
    dataset_id: int | None = None
    model: str | None = Field(None, description="Optional override of the configured LLM model.")


class AnnotationPlanRefineRequest(AnnotationPlanRequest):
    current_plan: "PlanDraft"
    message: str = Field(..., min_length=1, max_length=2000)


# -- What the LLM answers -------------------------------------------------------------

class MetricQuantity(BaseModel):
    """A measurement IQUANA computes from each subject object's outline or pixels."""
    kind: Literal["metric"] = "metric"
    metric: str = Field(..., description="A metric key from the catalog, e.g. 'area'.")


class CountQuantity(BaseModel):
    """How many objects of one label lie inside each subject object."""
    kind: Literal["count"] = "count"
    label: str = Field(..., description="A label nested (part of) the subject, e.g. 'Polyp'.")


class AttributeQuantity(BaseModel):
    """A value annotators record on each subject object."""
    kind: Literal["attribute"] = "attribute"
    attribute: str = Field(..., description="An attribute of the subject label, e.g. 'bleached'.")


class RatioQuantity(BaseModel):
    """One quantity of the subject divided by another, e.g. polyps per area."""
    kind: Literal["ratio"] = "ratio"
    numerator: Annotated[Union[MetricQuantity, CountQuantity], Field(discriminator="kind")]
    denominator: Annotated[Union[MetricQuantity, CountQuantity], Field(discriminator="kind")]


Quantity = Annotated[
    Union[MetricQuantity, CountQuantity, AttributeQuantity, RatioQuantity],
    Field(discriminator="kind"),
]


class MeasurementDraft(BaseModel):
    name: str = Field(..., min_length=1, max_length=80, description="Short name, e.g. 'Polyp density'.")
    subject: str = Field(..., description="The label whose objects are measured.")
    quantity: Quantity
    group_by: list[str] = Field(default_factory=list, max_length=3,
                                description="Metadata keys or attributes to compare across.")
    aggregate: Literal["mean", "median", "sum", "count", "share"] = Field(
        "mean", description="'share' for the fraction per value of a yes/no or categorical attribute.")
    requested: bool = Field(True, description="True if the description asks for it; false if you suggest it.")
    rationale: str = Field("", max_length=300, description="One sentence: why this answers the goal.")


class NotExpressible(BaseModel):
    """Something the description asks for that the measurement grammar cannot say."""
    need: str = Field(..., max_length=200)
    reason: str = Field(..., max_length=300)


class PlanDraft(BaseModel):
    measurements: list[MeasurementDraft] = Field(default_factory=list, max_length=MAX_MEASUREMENTS)
    labels: list[DraftLabel] = Field(default_factory=list)
    not_expressible: list[NotExpressible] = Field(default_factory=list, max_length=5)
    open_questions: list[str] = Field(
        default_factory=list, max_length=3,
        description="Questions whose answer would change the schema and that the description leaves open.")

    @model_validator(mode="after")
    def _references_resolve(self, info: ValidationInfo) -> "PlanDraft":
        """Check every reference while the LLM can still fix it.

        Runs only with a validation context (the LLM call passes one): a failure here is
        sent back to the model, which retries. Missing metadata is not an error -- the
        user may still have to add a column -- so it is reported later, not here.
        """
        context = info.context or {}
        metrics: dict[str, dict] | None = context.get("metrics")
        if metrics is None:
            return self
        from app.services.annotation_plan import reference_problems  # noqa: PLC0415 (cycle)
        problems = reference_problems(self, metrics, max_depth=context.get("max_depth"),
                                      max_labels=context.get("max_labels"))
        if problems:
            raise ValueError("Fix these references: " + "; ".join(problems))
        return self


AnnotationPlanRefineRequest.model_rebuild()


# -- What the API returns -------------------------------------------------------------

class CompiledDerivedMetric(BaseModel):
    """A derived-metric definition with labels by name, for a dataset that does not exist yet.

    Rollups name their labels in ``label_names`` instead of ``label_ids``; the caller swaps
    names for ids once the labels are created.
    """
    key: str
    name: str
    description: str = ""
    label_names: list[str]
    expression: dict


class CompiledMeasurement(BaseModel):
    """What one measurement adds to the dataset when it is applied."""
    metrics: list[str] = Field(default_factory=list, description="Registry keys for the quantification profile.")
    derived: list[CompiledDerivedMetric] = Field(default_factory=list)


class MeasurementCheck(BaseModel):
    #: ``available``: everything resolves; ``needs_metadata``: a group-by key is not in the
    #: data yet; ``not_supported``: IQUANA cannot compute it (see ``problems``).
    status: Literal["available", "needs_metadata", "not_supported"]
    missing_metadata: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    compiled: CompiledMeasurement = Field(default_factory=CompiledMeasurement)


class AnnotationPlanResponse(BaseModel):
    success: bool = True
    plan: PlanDraft
    #: One per measurement, in the same order.
    checks: list[MeasurementCheck]
