"""Calling an LLM: the one path every LLM feature goes through.

A feature resolves the key first, then asks for a structured answer::

    config = llm.resolve(user, db, dataset_id)
    draft = llm.structured(config, db, username=user.username, feature="label_space.generate",
                           prompt=PROMPT, response_model=LabelSpaceDraft,
                           messages=[{"role": "user", "content": "..."}], dataset_id=dataset_id)

`resolve` refuses when the dataset has the ``llm`` AI tool switched off (403) or when no
key applies (503, saying where to add one). Which key applies is decided by
`app.services.credentials.resolve_llm`.

`structured` calls the provider through LiteLLM (one call signature for ~100 providers)
and Instructor (validates the answer against a Pydantic model and retries on errors).
It also does what every feature would otherwise have to remember:

* It writes one ``llm_calls`` row per call, also when the call fails: who, what for,
  whose key, tokens, estimated cost and duration (see `app.services.llm_usage`).
* It stores the system prompt once in ``llm_prompts``, keyed by a hash of its text and
  the response schema, so every result can be traced to the exact prompt behind it.
  A changed prompt gets a new hash by itself; there is no version number to forget.
* It refuses to send images unless the dataset allows it (``datasets.llm_images_allowed``,
  off by default). Build image parts with `image_part`.
* It records that a personal or organisation key was used.

The calls are blocking. Call them from a ``def`` route (FastAPI runs those in a thread
pool) or a Celery task, not from an ``async def`` route.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass
from functools import cached_property
from logging import getLogger
from typing import Any, TypeVar

from fastapi import HTTPException, status
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.datasets import Datasets
from app.database.llm_calls import LlmCalls, LlmPrompts
from app.schemas.auth_user import AuthenticatedUser
from app.services import ai_tools
from app.services import credentials as credentials_service
from app.services.credentials import LlmConfig

logger = getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

NO_KEY_MESSAGE = (
    "There is no LLM key to use. Add a personal key to your account, ask your "
    "organisation's admins for one, or an admin can set the instance's under Admin -> Settings."
)
LLM_OFF_MESSAGE = "LLM assistants are switched off for this dataset."
IMAGES_OFF_MESSAGE = (
    "Sending images to the LLM provider is switched off for this dataset. "
    "Its owner can switch it on in the dataset's AI tool settings."
)


@dataclass(frozen=True)
class Prompt:
    """A named system prompt. Define one per feature, at module level."""

    #: Short name in code, e.g. ``label_space``. Shown in the usage log.
    name: str
    system: str

    @cached_property
    def _system_bytes(self) -> bytes:
        return f"{self.name}\n{self.system}".encode()

    def version(self, response_schema: str | None) -> str:
        """The hash that identifies this prompt together with its response schema."""
        digest = hashlib.sha256(self._system_bytes)
        if response_schema:
            digest.update(b"\n")
            digest.update(response_schema.encode())
        return digest.hexdigest()[:16]


# -- Which key ---------------------------------------------------------------------

def availability(user: AuthenticatedUser, db: Session,
                 dataset_id: int | None = None) -> tuple[LlmConfig | None, str | None]:
    """The key a call would use, or None and the reason why there is none."""
    if not ai_tools.is_enabled(dataset_id, ai_tools.AiTool.LLM, db):
        return None, LLM_OFF_MESSAGE
    config = credentials_service.resolve_llm(user, db, dataset_id)
    if config is None:
        return None, NO_KEY_MESSAGE
    return config, None


def resolve(user: AuthenticatedUser, db: Session, dataset_id: int | None = None) -> LlmConfig:
    """The key for this caller's LLM call: 403 if the dataset has LLMs off, 503 if no key applies."""
    if not ai_tools.is_enabled(dataset_id, ai_tools.AiTool.LLM, db):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=LLM_OFF_MESSAGE)
    config = credentials_service.resolve_llm(user, db, dataset_id)
    if config is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NO_KEY_MESSAGE)
    return config


# -- Images ------------------------------------------------------------------------

def image_part(data: bytes, mime_type: str = "image/png") -> dict:
    """One image as a message content part, in the OpenAI format LiteLLM translates."""
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}


def count_images(messages: list[dict]) -> int:
    count = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            count += sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
    return count


def _ensure_images_allowed(image_count: int, dataset_id: int | None, db: Session) -> None:
    if not image_count:
        return
    allowed = dataset_id is not None and bool(
        db.query(Datasets.llm_images_allowed).filter_by(id=dataset_id).scalar())
    if not allowed:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=IMAGES_OFF_MESSAGE)


# -- The call ----------------------------------------------------------------------

def _send(kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """Send one structured request; return (parsed answer, raw completion). Tests replace this."""
    # Imported lazily so the rest of the app runs without the optional deps installed.
    try:
        import instructor
        import litellm
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="LLM features need the 'litellm' and 'instructor' packages.") from exc
    mode = instructor.Mode.JSON_SCHEMA if kwargs.pop("_mode", "tools") == "json_schema" else instructor.Mode.TOOLS
    client = instructor.from_litellm(litellm.completion, mode=mode)
    return client.chat.completions.create_with_completion(**kwargs)


#: Models that refused function tools in this process (e.g. OpenAI reasoning models on
#: chat completions); they get the answer as a JSON schema instead.
_TOOLS_REFUSED: set[str] = set()


def _mode_for(model: str) -> str:
    """How to ask for structured output. OpenAI and Azure support a JSON schema for every
    current model, reasoning models included, which do not accept function tools."""
    if model in _TOOLS_REFUSED or model.split("/", 1)[0] in {"openai", "azure"}:
        return "json_schema"
    return "tools"


def _tools_refused(exc: Exception) -> bool:
    message = str(exc).lower()
    return "tool" in message and any(word in message for word in ("not supported", "unsupported", "does not support"))


def _tokens(usage: Any) -> tuple[int | None, int | None]:
    if usage is None or isinstance(usage, int):
        return None, None
    prompt = getattr(usage, "prompt_tokens", None)
    if prompt is None:
        prompt = getattr(usage, "input_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if completion is None:
        completion = getattr(usage, "output_tokens", None)
    return prompt, completion


def _failure_usage(exc: Exception) -> Any:
    """The tokens a failed call still used, so its cost is counted.

    Instructor reports them in two places: ``total_usage`` after retries, and the last
    completion's ``usage`` when an answer was cut short (``IncompleteOutputException``, the
    provider's output limit), which has no ``total_usage``. A provider bills such a call, so
    it must not count as free.
    """
    usage = getattr(exc, "total_usage", None)
    if any(tokens for tokens in _tokens(usage)):
        return usage
    fallback = getattr(getattr(exc, "last_completion", None), "usage", None)
    return fallback if fallback is not None else usage


def _cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if input_tokens is None and output_tokens is None:
        return None
    try:
        import litellm
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=input_tokens or 0, completion_tokens=output_tokens or 0)
    except Exception:  # noqa: BLE001 - an unknown model has no price; that is not an error
        return None
    return prompt_cost + completion_cost


REFUSED_MESSAGE = ("The LLM provider refused this request: its safety filter flagged it. "
                   "This is sometimes a false alarm; rephrase the message and send it again.")


def _refused_by_provider(error: Exception) -> bool:
    """A provider's content filter refused the request (not an outage, not a bad key)."""
    message = str(error).lower()
    return type(error).__name__ == "ContentPolicyViolationError" or any(
        phrase in message for phrase in ("safety system", "content policy", "content_policy", "content_filter"))


def _redact(text: str, secret: str) -> str:
    """`text` without the API key. Some providers echo a rejected key in their error."""
    return text.replace(secret, "***") if secret else text


def _store_prompt(db: Session, prompt: Prompt, response_schema: str | None) -> str:
    version = prompt.version(response_schema)
    if db.get(LlmPrompts, version) is None:
        try:
            with db.begin_nested():
                db.add(LlmPrompts(hash=version, name=prompt.name, system=prompt.system,
                                  response_schema=response_schema))
        except IntegrityError:
            pass  # another worker stored the same version first
    return version


def structured(config: LlmConfig, db: Session, *, username: str | None, feature: str,
               prompt: Prompt, response_model: type[T], messages: list[dict],
               dataset_id: int | None = None, model: str | None = None,
               temperature: float | None = None, max_retries: int = 2,
               context: dict[str, Any] | None = None) -> T:
    """Ask for an answer that validates as `response_model`, and log the call.

    `messages` are the user (and assistant) turns; the system prompt comes from `prompt`.
    `context` is handed to the validators of `response_model` (Pydantic's validation
    context), so they can check the answer against the database; a validator that raises
    makes Instructor send the error back to the model and retry.

    Provider errors become a 502. Nothing the provider says is trusted beyond the
    validation of `response_model`: callers still check the answer against the database.
    """
    image_count = count_images(messages)
    _ensure_images_allowed(image_count, dataset_id, db)

    response_schema = json.dumps(response_model.model_json_schema(), sort_keys=True)
    prompt_hash = _store_prompt(db, prompt, response_schema)
    model_id = model or config.model
    kwargs: dict[str, Any] = dict(
        model=model_id,
        response_model=response_model,
        messages=[{"role": "system", "content": prompt.system}, *messages],
        api_key=config.api_key,
        max_retries=max_retries,
        # LiteLLM leaves out parameters a known model does not take.
        drop_params=True,
    )
    # Only when a feature asks for one: reasoning models (e.g. OpenAI's gpt-5 family)
    # refuse any temperature but their default.
    if temperature is not None:
        kwargs["temperature"] = temperature
    if config.api_base:
        kwargs["api_base"] = config.api_base
    if context is not None:
        kwargs["context"] = context

    started = time.monotonic()
    error: Exception | None = None
    usage = None
    answer = None
    try:
        mode = _mode_for(model_id)
        try:
            answer, completion = _send({**kwargs, "_mode": mode})
        except Exception as exc:  # noqa: BLE001 - retried once without tools
            if mode != "tools" or not _tools_refused(exc):
                raise
            _TOOLS_REFUSED.add(model_id)
            answer, completion = _send({**kwargs, "_mode": "json_schema"})
        usage = getattr(completion, "usage", None)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - normalise any provider error
        error = exc
        usage = _failure_usage(exc)
        logger.warning("LLM call for %s failed: %s", feature, _redact(str(exc), config.api_key))
    duration_ms = int((time.monotonic() - started) * 1000)

    input_tokens, output_tokens = _tokens(usage)
    db.add(LlmCalls(
        username=username, dataset_id=dataset_id, organization_id=config.organization_id,
        feature=feature, key_source=config.source, credential_id=config.credential_id,
        model=model_id, prompt_hash=prompt_hash, input_tokens=input_tokens,
        output_tokens=output_tokens, cost_usd=_cost(model_id, input_tokens, output_tokens),
        image_count=image_count, duration_ms=duration_ms, succeeded=error is None,
        error=_redact(str(error), config.api_key)[:500] if error is not None else None,
    ))
    db.commit()
    credentials_service.mark_used(config, db)

    if error is not None:
        if _refused_by_provider(error):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail=REFUSED_MESSAGE) from error
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"LLM request failed: {_redact(str(error), config.api_key)}") from error
    return answer
