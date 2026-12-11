"""Quantifying a selection instead of a whole dataset.

The data manager can load a selection of objects (or of images, meaning their objects)
into the quantification pages. The quantification code already narrows to one image
(``image_id``) at a handful of points; a selection narrows at the same points, to the
selected objects. Rather than threading a second parameter through every summary,
distribution and export function, the selection is set for the duration of one request
with :func:`only_objects`, and :func:`restrict` applies it where ``image_id`` is applied.

The hierarchy lookup is deliberately not restricted: a rollup over children still finds
a selected child's parent, as the image scope also leaves it whole. Nor are the inputs of
derived metrics (see :func:`suspended`): a selected fragment's polyp density counts all its
polyps, selected or not; the selection decides which objects are reported, not what
their values are.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterable

from app.database.contours import Contours

_selected: ContextVar[frozenset[int] | None] = ContextVar("quantification_selection", default=None)


@contextmanager
def only_objects(contour_ids: Iterable[int] | None):
    """Quantify only these objects while the block runs; None leaves everything in."""
    if contour_ids is None:
        yield
        return
    token = _selected.set(frozenset(int(cid) for cid in contour_ids))
    try:
        yield
    finally:
        _selected.reset(token)


def restrict(query):
    """``query`` (over ``Contours``) narrowed to the selection, if one is set."""
    selected = _selected.get()
    return query if selected is None else query.filter(Contours.id.in_(selected))


def active() -> bool:
    return _selected.get() is not None


def selected() -> frozenset[int] | None:
    """The selected object ids, or None when the whole scope is quantified."""
    return _selected.get()


@contextmanager
def suspended():
    """Lift the selection while the block runs, e.g. to compute values that depend on
    objects outside it; report only the selected ones afterwards (see :func:`selected`)."""
    token = _selected.set(None)
    try:
        yield
    finally:
        _selected.reset(token)


def select_for_request(contour_ids: Iterable[int] | None) -> None:
    """Set the selection for the rest of the current request (None: no selection).

    Each request runs in its own context, so this cannot leak into another request;
    work handed to the thread pool inherits it.
    """
    _selected.set(None if contour_ids is None else frozenset(int(cid) for cid in contour_ids))


def objects_of_selection(db, dataset_id: int, selection_id: int | None) -> list[int] | None:
    """The objects a saved selection stands for: its objects plus every object on its
    images. None when no selection is asked for.

    :raises LookupError: when the selection does not exist in this dataset.
    """
    if selection_id is None:
        return None
    from app.database.images import Images
    from app.database.masks import Masks
    from app.database.object_selections import ObjectSelections

    selection = db.query(ObjectSelections).filter_by(id=selection_id, dataset_id=dataset_id).first()
    if selection is None:
        raise LookupError(f"Dataset {dataset_id} has no selection {selection_id}.")
    ids = set(int(cid) for cid in selection.contour_ids or [])
    if selection.image_ids:
        ids |= {cid for (cid,) in (db.query(Contours.id)
                                   .join(Masks, Masks.id == Contours.mask_id)
                                   .join(Images, Images.id == Masks.image_id)
                                   .filter(Images.dataset_id == dataset_id,
                                           Images.id.in_(selection.image_ids)))}
    return sorted(ids)
