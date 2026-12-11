"""A saved selection of objects and images from the data manager.

Selecting in the data manager is client state; loading a selection into the
quantification pages needs the server to know it, and a link to it should survive a
reload or be shareable. So the selection is saved as a snapshot, the way the review and
annotation queues are: what was selected when, by whom. Objects deleted since simply
drop out.
"""
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped

from app.database import database


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ObjectSelections(database):
    __tablename__ = "object_selections"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"),
                                     nullable=False, index=True)
    created_by: Mapped[str] = Column(String, ForeignKey("users.username", ondelete="SET NULL",
                                                        onupdate="CASCADE"), nullable=True)
    created_at: Mapped[datetime] = Column(DateTime, nullable=False, default=_utcnow)
    #: Selected objects, and selected images (which stand for all their objects).
    contour_ids = Column(JSON, nullable=False, default=list)
    image_ids = Column(JSON, nullable=False, default=list)
