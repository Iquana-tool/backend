"""Annotation preparation: propose what to measure and what to annotate for a goal.

Nothing here writes to a dataset. The proposal comes back to the caller, who reviews and
edits it and then applies it with the existing endpoints (labels, attributes, derived
metrics, quantification profile). The creation wizard does that when it creates the
dataset.

Routes are plain ``def``: the LLM call blocks, and FastAPI runs them in its thread pool.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_session
from app.schemas.annotation_plan import (
    AnnotationPlanRefineRequest,
    AnnotationPlanRequest,
    AnnotationPlanResponse,
)
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import Permission
from app.services import annotation_plan, llm
from app.services.auth import get_current_user
from app.services.credentials import LlmConfig
from app.services.permissions import ensure_global_permission, ensure_permission

router = APIRouter(prefix="/annotation_plan", tags=["Annotation plan"])


def _llm_for(user: AuthenticatedUser, dataset_id: int | None, db: Session) -> LlmConfig:
    """For an existing dataset, the right to change its labels; else, to create datasets."""
    if dataset_id is not None:
        ensure_permission(user, dataset_id, Permission.LABEL_MANAGE)
    else:
        ensure_global_permission(user, Permission.DATASET_CREATE)
    return llm.resolve(user, db, dataset_id)


@router.post("/propose", response_model=AnnotationPlanResponse)
def propose(request: AnnotationPlanRequest,
            db: Session = Depends(get_session),
            user: AuthenticatedUser = Depends(get_current_user)):
    """Measurements for the described goal, and the label space they need, each checked."""
    config = _llm_for(user, request.dataset_id, db)
    return annotation_plan.propose(config, db, user.username, request)


@router.post("/refine", response_model=AnnotationPlanResponse)
def refine(request: AnnotationPlanRefineRequest,
           db: Session = Depends(get_session),
           user: AuthenticatedUser = Depends(get_current_user)):
    """Revise a proposal from a follow-up instruction ("also count the polyps")."""
    config = _llm_for(user, request.dataset_id, db)
    return annotation_plan.refine(config, db, user.username, request)
