"""The setup assistant's chat on one dataset (see ``app.services.setup_assistant``).

Talking to the assistant needs the right to change the dataset's labels and to see its
images: the chat sends file names and image metadata to the LLM and shows them back.
Applying the proposal also needs the right to change the dataset. Routes are plain ``def``: the LLM call
blocks, and FastAPI runs them in its thread pool.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_session
from app.database.datasets import Datasets
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import Permission
from app.schemas.setup_assistant import ApplyRequest, ApplyResult, AssistantState, SendMessage
from app.services import llm, setup_assistant
from app.services.auth import get_current_user
from app.services.permissions import ensure_permission

router = APIRouter(prefix="/datasets/{dataset_id}/assistant", tags=["Setup assistant"])


def _dataset(db: Session, dataset_id: int) -> Datasets:
    dataset = db.get(Datasets, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dataset


def _ensure_can_chat(user: AuthenticatedUser, dataset_id: int) -> None:
    ensure_permission(user, dataset_id, Permission.LABEL_MANAGE)
    ensure_permission(user, dataset_id, Permission.IMAGE_READ)


def _state(db: Session, user: AuthenticatedUser, dataset: Datasets) -> AssistantState:
    config, reason = llm.availability(user, db, dataset.id)
    return setup_assistant.state(db, dataset, enabled=config is not None, reason=reason,
                                 model=config.model if config else None,
                                 key_source=config.source if config else None)


@router.get("", response_model=AssistantState)
def get_assistant(dataset_id: int, db: Session = Depends(get_session),
                  user: AuthenticatedUser = Depends(get_current_user)):
    """The conversation so far and the current proposal, with checks, calibrations and models."""
    _ensure_can_chat(user, dataset_id)
    return _state(db, user, _dataset(db, dataset_id))


@router.post("/messages", response_model=AssistantState)
def send_message(dataset_id: int, body: SendMessage, db: Session = Depends(get_session),
                 user: AuthenticatedUser = Depends(get_current_user)):
    """Send a message (or nothing, to let the assistant start) and get its answer."""
    _ensure_can_chat(user, dataset_id)
    dataset = _dataset(db, dataset_id)
    config = llm.resolve(user, db, dataset_id)
    setup_assistant.send(config, db, user, dataset, body.content, body.share_images)
    db.refresh(dataset)
    return _state(db, user, dataset)


@router.post("/apply", response_model=ApplyResult)
def apply_proposal(dataset_id: int, body: ApplyRequest, db: Session = Depends(get_session),
                   user: AuthenticatedUser = Depends(get_current_user)):
    """Write the chosen parts of the proposal to the dataset. Nothing is deleted."""
    _ensure_can_chat(user, dataset_id)
    ensure_permission(user, dataset_id, Permission.DATASET_UPDATE)
    return setup_assistant.apply(db, _dataset(db, dataset_id), user.username, body.sections, body.measurements)
