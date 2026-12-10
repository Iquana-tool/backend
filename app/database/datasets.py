from sqlalchemy import JSON, Boolean, Column, ForeignKey, Index, Integer, String, Text, false
from sqlalchemy.orm import relationship

from . import database

#: The description says what the data is, where it comes from and what the dataset is for.
#: The annotation-plan assistant reads it, so it is long enough for a paragraph or two.
MAX_DESCRIPTION = 4000


class Datasets(database):
    """ Represents a dataset in the database."""
    __tablename__ = 'datasets'
    __table_args__ = (
        # A unique index rather than `unique=True`: databases from before names had
        # to be unique got this index (after deduplication) instead of a constraint,
        # and declaring it the same way keeps every database on one shape.
        Index("uq_datasets_name", "name", unique=True),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(50), nullable=False)
    description = Column(Text, nullable=True)
    dataset_type = Column(String(20), nullable=False)  # Type of dataset, e.g., "image", "scan", "DICOM"
    folder_path = Column(String(255), nullable=False)  # Path to the dataset folder on disk
    # Immutable provenance: who created the dataset. Control over it lives on the
    # membership row with role "owner", so ownership can be transferred. RESTRICT
    # rather than CASCADE: deleting an account must never take its datasets with it
    # -- deactivate the account instead.
    created_by = Column(String, ForeignKey("users.username", ondelete="RESTRICT", onupdate="CASCADE"), nullable=False)
    # When on, a contour cannot be approved by the person who authored it. Off by
    # default so a single owner working alone can still finish their own dataset;
    # turn it on for multi-annotator work where "finished" has to mean "checked by
    # someone else".
    require_independent_review = Column(Boolean, nullable=False, default=False)
    # The organisation the dataset belongs to; NULL for a personal dataset. Decides
    # which teams it can be shared with and whose admins can reassign its owner.
    # RESTRICT: an organisation is only deleted once its datasets have moved.
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="RESTRICT"),
                             nullable=True, index=True)
    # AI tools switched off for this dataset, comma-separated (see app.services.ai_tools).
    # Empty or NULL means every tool is available.
    disabled_ai_tools = Column(String(255), nullable=True)
    # Whether LLM features may send this dataset's images to the LLM provider. Off by
    # default, unlike the AI tool switches: images leave the instance with it, to
    # whichever provider the key in use belongs to (see app.services.llm).
    llm_images_allowed = Column(Boolean, nullable=False, default=False, server_default=false())
    # The queue settings a curator recommends, per queue ("annotation", "review"): each
    # {"settings", "reason", "updated_by", "updated_at"} (see app.services.queue_recommendation).
    # NULL when nothing is recommended.
    recommended_queues = Column(JSON, nullable=True)

    owner = relationship("Users", back_populates="owned_datasets", foreign_keys=[created_by])
    memberships = relationship("DatasetMembers",
                               back_populates="dataset",
                               cascade="all, delete-orphan")
    invites = relationship("DatasetInvites",
                           back_populates="dataset",
                           cascade="all, delete-orphan")
    # Read-only list of collaborators, kept for call sites that only need the users.
    shared_with = relationship("Users",
                               secondary="dataset_members",
                               primaryjoin="Datasets.id == DatasetMembers.dataset_id",
                               secondaryjoin="Users.username == DatasetMembers.username",
                               viewonly=True)
