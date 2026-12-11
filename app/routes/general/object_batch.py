"""Acting on many selected objects at once, from the data manager.

The data manager selects objects across images (by a query, by hand, or both) and acts
on the selection: accept them (review approval), send them back to their annotators with
a reason, or remove them (a reviewer's reject). Each action does per object what the
single-object path does -- the same separation of duties, the same rejection record,
the same undo history per image -- and reports per object what it did and what it
skipped, rather than failing the whole batch for one object.

Attributes, relationships, metadata and image deletion have batch endpoints of their
own already (``/scene-graph/...`` and ``/image_metadata/...``).
"""
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from app.database import get_session
from app.exceptions import SceneGraphNotFoundError
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import Permission
from app.schemas.review import RejectionCreate, RejectionReason
from app.services.database_access import annotation_history as history_db
from app.services.database_access import contours as contours_db
from app.services.database_access import rejections as rejections_db
from app.services.database_access import scene_graph as graph_db
from app.services.permissions import require

router = APIRouter(prefix="/datasets", tags=["objects"])

MAX_BATCH = 5000


class ObjectSelection(BaseModel):
    contour_ids: list[int] = Field(..., min_length=1, max_length=MAX_BATCH)


class SendBack(ObjectSelection):
    reason: RejectionReason
    note: str | None = Field(None, max_length=1000)

    @model_validator(mode="after")
    def _note_for_other(self):
        if self.reason == RejectionReason.OTHER and not (self.note or "").strip():
            raise ValueError("Say what is wrong when the reason is 'other'.")
        return self


def _contours(db: Session, dataset_id: int, ids: list[int]) -> dict:
    try:
        return graph_db.contours_in_dataset(db, dataset_id, ids)
    except SceneGraphNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.post("/{dataset_id}/objects/approve")
async def approve_objects(
        dataset_id: int,
        body: ObjectSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.REVIEW_APPROVE)),
):
    """Accept the selected objects: record the caller's approval on each.

    Approvals add up; an object the caller already approved stays as it is. Objects the
    caller may not approve (their own, under independent review) are skipped.
    """
    _contours(db, dataset_id, body.contour_ids)
    approved, skipped = [], []
    for contour_id in dict.fromkeys(body.contour_ids):
        if await contours_db.review_contour(contour_id, user, db, strict=False):
            approved.append(contour_id)
        else:
            skipped.append(contour_id)
    return {"success": True, "approved": approved, "skipped": skipped}


@router.post("/{dataset_id}/objects/send-back")
async def send_back_objects(
        dataset_id: int,
        body: SendBack,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.REVIEW_REJECT)),
):
    """Send the selected objects back to their annotators, each with the same reason.

    One rejection per object, as when a reviewer sends one object back on the canvas:
    its image leaves the review queue and returns to the annotator's work list.
    """
    sent = []
    masks = defaultdict(list)
    for contour in _contours(db, dataset_id, body.contour_ids).values():
        masks[contour.mask_id].append(contour.id)
    for mask_id, contour_ids in masks.items():
        for contour_id in contour_ids:
            await rejections_db.reject(
                mask_id, RejectionCreate(reason=body.reason, note=body.note, contour_id=contour_id),
                username=user.username, db=db)
            sent.append(contour_id)
    return {"success": True, "sent_back": sent, "images": len(masks)}


@router.post("/{dataset_id}/objects/delete")
async def delete_objects(
        dataset_id: int,
        body: ObjectSelection,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_DELETE_OWN)),
):
    """Remove the selected objects with everything nested in them (a reviewer's reject).

    Each removal goes into its image's undo history, as a delete on the canvas does.
    Objects made by someone else need ``annotation.edit_any``; without it they are
    skipped. A selected child of a selected parent goes with its parent.
    """
    contours = _contours(db, dataset_id, body.contour_ids)
    may_edit_any = user.has_permission(dataset_id, Permission.ANNOTATION_EDIT_ANY)
    allowed = [cid for cid, c in contours.items()
               if may_edit_any or c.author_username in (None, user.username)]
    skipped = sorted(set(contours) - set(allowed))
    deleted = []
    group_id = history_db.new_group_id()
    for contour_id in contours_db.top_level_contour_ids(allowed, db):
        mask_id = contours[contour_id].mask_id
        snapshot = history_db.snapshot_subtree(contour_id, db)
        await contours_db.delete_contour(contour_id, db)
        history_db.record_delete(db, mask_id, user.username, snapshot, group_id)
        deleted += [entry["id"] for entry in (snapshot or {}).get("contours", [])]
    return {"success": True, "deleted_ids": deleted, "skipped": skipped}


# ---------------------------------------------------------------------------
# Saved selections (for the quantification pages)
# ---------------------------------------------------------------------------

class SelectionCreate(BaseModel):
    contour_ids: list[int] = Field(default_factory=list, max_length=MAX_BATCH)
    image_ids: list[int] = Field(default_factory=list, max_length=MAX_BATCH)


@router.post("/{dataset_id}/selections", status_code=status.HTTP_201_CREATED)
async def save_selection(
        dataset_id: int,
        body: SelectionCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    """Save a selection so the quantification pages can be scoped to it
    (``?selection_id=``). Images stand for all their objects."""
    from app.database.images import Images
    from app.database.object_selections import ObjectSelections

    if not body.contour_ids and not body.image_ids:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Select at least one object or image.")
    _contours(db, dataset_id, body.contour_ids)
    images = {i for (i,) in db.query(Images.id).filter(Images.dataset_id == dataset_id,
                                                        Images.id.in_(body.image_ids))}
    if set(body.image_ids) - images:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Some images are not in this dataset.")
    selection = ObjectSelections(dataset_id=dataset_id, created_by=user.username,
                                 contour_ids=sorted(set(body.contour_ids)), image_ids=sorted(images))
    db.add(selection)
    db.commit()
    return {"success": True, **_selection_dict(db, selection)}


def _selection_dict(db: Session, selection) -> dict:
    from app.database.contours import Contours
    from app.database.masks import Masks

    # The images the selection touches, in order, for stepping through on the per-image page.
    image_ids = set(selection.image_ids or [])
    if selection.contour_ids:
        image_ids |= {i for (i,) in (db.query(Masks.image_id)
                                     .join(Contours, Contours.mask_id == Masks.id)
                                     .filter(Contours.id.in_(selection.contour_ids)))}
    return {"id": selection.id, "dataset_id": selection.dataset_id,
            "created_by": selection.created_by,
            "created_at": selection.created_at.isoformat() if selection.created_at else None,
            "contour_ids": selection.contour_ids, "image_ids": selection.image_ids,
            "touched_image_ids": sorted(image_ids)}


@router.get("/{dataset_id}/selections/{selection_id}")
async def get_selection(
        dataset_id: int,
        selection_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require(Permission.ANNOTATION_READ)),
):
    from app.database.object_selections import ObjectSelections

    selection = db.query(ObjectSelections).filter_by(id=selection_id, dataset_id=dataset_id).first()
    if selection is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such selection.")
    return {"success": True, **_selection_dict(db, selection)}
