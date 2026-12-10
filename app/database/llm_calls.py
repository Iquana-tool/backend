"""A record of every LLM call: who made it, for what, with whose key, and what it cost.

``llm_calls`` has one row per call to the provider, written by ``app.services.llm``
whether the call succeeded or not. It answers "who spent what on whose key" for the
account page, an organisation's admins and the instance's admins.

``llm_prompts`` holds each version of a system prompt once, keyed by a hash of its
text and of the response schema. A call row points at the version it used, so the
exact prompt behind any result can be read back later, for example for a paper.
"""
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text

from app.database import database
from app.database.users import utc_now


class LlmPrompts(database):
    __tablename__ = "llm_prompts"

    #: First 16 hex characters of the SHA-256 of name, system prompt and response schema.
    hash = Column(String(16), primary_key=True)
    #: The prompt's name in code, e.g. ``label_space``.
    name = Column(String(64), nullable=False)
    system = Column(Text, nullable=False)
    #: The JSON schema the answer had to follow, or NULL for a plain-text answer.
    response_schema = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)


class LlmCalls(database):
    __tablename__ = "llm_calls"
    __table_args__ = (
        Index("ix_llm_calls_username_created_at", "username", "created_at"),
        Index("ix_llm_calls_organization_id_created_at", "organization_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, default=utc_now, index=True)
    username = Column(String, ForeignKey("users.username", ondelete="SET NULL", onupdate="CASCADE"),
                      nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    #: The organisation the work belonged to (see ``credentials.work_organization``).
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True)
    #: What asked, e.g. ``label_space.generate``.
    feature = Column(String(64), nullable=False)
    #: Whose key paid: ``personal``, ``organization`` or ``instance``.
    key_source = Column(String(16), nullable=False)
    credential_id = Column(Integer, ForeignKey("credentials.id", ondelete="SET NULL"), nullable=True)
    #: The LiteLLM model id the call went to.
    model = Column(String(200), nullable=False)
    prompt_hash = Column(String(16), ForeignKey("llm_prompts.hash", ondelete="SET NULL"), nullable=True)
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    #: Estimated by LiteLLM's price list; NULL for a model it has no price for.
    cost_usd = Column(Float, nullable=True)
    #: How many images went to the provider with this call.
    image_count = Column(Integer, nullable=False, default=0)
    duration_ms = Column(Integer, nullable=True)
    succeeded = Column(Boolean, nullable=False)
    #: The provider's error, shortened. NULL when the call succeeded.
    error = Column(String(500), nullable=True)
