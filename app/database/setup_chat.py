"""The setup assistant's conversation on one dataset.

A user sets a dataset up by chatting with an assistant (see ``app.services.setup_assistant``).
Every turn is stored, so the conversation survives a reload, can be continued later and
records how the setup came about.

An assistant message carries ``proposal``: the whole proposal (description, measurements and
label space) as it stood after that turn. The newest one is the current proposal; earlier
ones are its history. An ``event`` message records something the user did outside the chat,
such as applying part of the proposal.
"""
from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String, Text

from app.database import database
from app.database.users import utc_now

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_EVENT = "event"


class SetupChatMessages(database):
    __tablename__ = "setup_chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    #: ``user``, ``assistant`` or ``event``.
    role = Column(String(16), nullable=False)
    content = Column(Text, nullable=False, default="")
    #: Assistant messages: the proposal after this turn (see the module docstring).
    proposal = Column(JSON, nullable=True)
    #: Assistant messages: short answers the user can click, e.g. ["Yes, show one image"].
    suggestions = Column(JSON, nullable=True)
    #: Assistant messages: whether the assistant asked to see an image.
    wants_image = Column(Integer, nullable=False, default=0)
    #: User messages: the images sent to the LLM with this message.
    image_ids = Column(JSON, nullable=True)
    created_by = Column(String, ForeignKey("users.username", ondelete="SET NULL", onupdate="CASCADE"),
                        nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)
    llm_call_id = Column(Integer, ForeignKey("llm_calls.id", ondelete="SET NULL"), nullable=True)
