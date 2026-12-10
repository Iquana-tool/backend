"""The shared LLM path: switches, image opt-in, the usage log and its summaries.

The fixture:

* organisation "Lab": ann (admin), bob (member); it has its own key;
* dataset "Reef" in Lab, owned by ann, bob is an annotator;
* bob also has a personal key, which pays for his calls in Lab;
* the instance key pays for solo, who is in no organisation.

The provider is never called: ``llm._send`` is replaced by a fake that returns a
parsed answer and a completion with token counts.
"""
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import database, get_session, import_models
from app.database.credentials import Credentials
from app.database.dataset_members import DatasetMembers
from app.database.datasets import Datasets
from app.database.instance_settings import InstanceSettings
from app.database.llm_calls import LlmCalls, LlmPrompts
from app.database.organizations import OrganizationMembers, Organizations
from app.database.users import Users
from app.routes.general.admin import router as admin_router
from app.routes.general.auth import router as auth_router
from app.routes.general.organizations import router as organizations_router
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import GlobalRole
from app.services import ai_tools, llm, secrets
from app.services import settings as settings_service
from app.services.auth import get_current_user

import_models()


class Answer(BaseModel):
    text: str


PROMPT = llm.Prompt(name="test", system="Answer briefly.")


def _key(db, *, username=None, organization_id=None, api_key: str, model="openai/gpt-4o"):
    db.add(Credentials(kind="llm", username=username, organization_id=organization_id, model=model,
                       secret=secrets.encrypt(api_key), hint=secrets.hint(api_key)))


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_service, "_ENV_SNAPSHOT", {})
    for variable in ("LABEL_SPACE_LLM_API_KEY", "LABEL_SPACE_LLM_MODEL", "LABEL_SPACE_LLM_API_BASE"):
        monkeypatch.delenv(variable, raising=False)

    engine = create_engine(f"sqlite:///{tmp_path / 'llm.db'}")
    database.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    db = Session()
    for username in ("ann", "bob", "solo"):
        db.add(Users(username=username, hashed_password="x"))
    db.add(Users(username="root", hashed_password="x", global_role=GlobalRole.ADMIN.value))
    lab = Organizations(name="Lab")
    db.add(lab)
    db.flush()
    db.add_all([
        OrganizationMembers(organization_id=lab.id, username="ann", role="admin"),
        OrganizationMembers(organization_id=lab.id, username="bob", role="member"),
    ])
    reef = Datasets(name="Reef", dataset_type="image", folder_path="/tmp/r", created_by="ann",
                    organization_id=lab.id)
    db.add(reef)
    db.flush()
    db.add(DatasetMembers(dataset_id=reef.id, username="bob", role="annotator",
                          extra_permissions=[], denied_permissions=[], granted_by="ann"))
    db.add_all([
        InstanceSettings(key="llm_api_key", value=secrets.encrypt("sk-instance")),
        InstanceSettings(key="llm_model", value="openai/gpt-4o-mini"),
    ])
    _key(db, organization_id=lab.id, api_key="sk-lab")
    _key(db, username="bob", api_key="sk-bob", model="anthropic/claude-sonnet-4-5")
    db.commit()
    ids = {"lab": lab.id, "reef": reef.id}
    db.close()

    sent = []

    def fake_send(kwargs):
        sent.append(kwargs)
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100)
        return Answer(text="ok"), SimpleNamespace(usage=usage)

    monkeypatch.setattr(llm, "_send", fake_send)

    def user(session, username):
        return AuthenticatedUser.from_query(session.query(Users).filter_by(username=username).one())

    def call(username, dataset_id=None, messages=None, prompt=PROMPT, feature="test.ask"):
        session = Session()
        try:
            caller = user(session, username)
            config = llm.resolve(caller, session, dataset_id)
            return llm.structured(config, session, username=username, feature=feature, prompt=prompt,
                                  response_model=Answer, dataset_id=dataset_id,
                                  messages=messages or [{"role": "user", "content": "hi"}])
        finally:
            session.close()

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(organizations_router)
    app.include_router(admin_router)
    caller = {"username": "ann"}

    def override_session():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user(session=Depends(override_session)):
        return user(session, caller["username"])

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_current_user] = override_user
    client = TestClient(app)

    def as_caller(username):
        caller["username"] = username
        return client

    yield {"call": call, "sent": sent, "ids": ids, "Session": Session, "as": as_caller,
           "monkeypatch": monkeypatch}
    engine.dispose()


def _calls(ctx) -> list[LlmCalls]:
    session = ctx["Session"]()
    try:
        return session.query(LlmCalls).order_by(LlmCalls.id).all()
    finally:
        session.close()


# -- The call ----------------------------------------------------------------------

def test_a_call_sends_the_system_prompt_and_logs_who_paid_and_what_it_cost(ctx):
    assert ctx["call"]("bob", ctx["ids"]["reef"]).text == "ok"

    sent = ctx["sent"][0]
    assert sent["api_key"] == "sk-bob"
    assert sent["messages"][0] == {"role": "system", "content": "Answer briefly."}
    assert "temperature" not in sent  # reasoning models refuse anything but their default
    [row] = _calls(ctx)
    assert (row.username, row.dataset_id, row.organization_id) == ("bob", ctx["ids"]["reef"], ctx["ids"]["lab"])
    assert (row.feature, row.key_source, row.model) == ("test.ask", "personal", "anthropic/claude-sonnet-4-5")
    assert (row.input_tokens, row.output_tokens, row.succeeded, row.image_count) == (1000, 100, True, 0)
    assert row.cost_usd and row.cost_usd > 0  # LiteLLM knows this model's price
    assert row.prompt_hash and row.duration_ms is not None


def test_a_prompt_is_stored_once_and_a_changed_prompt_gets_a_new_version(ctx):
    ctx["call"]("ann")
    ctx["call"]("ann")
    ctx["call"]("ann", prompt=llm.Prompt(name="test", system="Answer at length."))

    session = ctx["Session"]()
    prompts = session.query(LlmPrompts).all()
    session.close()
    assert len(prompts) == 2
    first, second, third = (row.prompt_hash for row in _calls(ctx))
    assert first == second != third
    assert '"text"' in next(p for p in prompts if p.hash == first).response_schema


def test_the_version_changes_with_the_response_schema_too():
    assert PROMPT.version('{"a": 1}') != PROMPT.version('{"b": 1}')


def test_a_failed_call_is_logged_and_becomes_a_502(ctx):
    def failing(_kwargs):
        error = RuntimeError("rate limited")
        error.total_usage = SimpleNamespace(prompt_tokens=50, completion_tokens=0)
        raise error

    ctx["monkeypatch"].setattr(llm, "_send", failing)
    with pytest.raises(HTTPException) as failed:
        ctx["call"]("solo")

    assert failed.value.status_code == 502
    [row] = _calls(ctx)
    assert (row.succeeded, row.error, row.key_source, row.input_tokens) == (False, "rate limited", "instance", 50)


def test_a_key_the_provider_echoes_is_not_shown_or_logged(ctx):
    def rejecting(kwargs):
        raise RuntimeError(f"Incorrect API key provided: {kwargs['api_key']}")

    ctx["monkeypatch"].setattr(llm, "_send", rejecting)
    with pytest.raises(HTTPException) as failed:
        ctx["call"]("solo")

    assert "sk-instance" not in failed.value.detail and "***" in failed.value.detail
    [row] = _calls(ctx)
    assert "sk-instance" not in row.error


def test_openai_models_get_a_json_schema_and_others_fall_back_when_tools_are_refused(ctx):
    assert llm._mode_for("openai/gpt-5.6-luna") == "json_schema"
    modes = []

    def refusing_tools(kwargs):
        modes.append(kwargs["_mode"])
        if kwargs["_mode"] == "tools":
            raise RuntimeError("Function tools with reasoning_effort are not supported for this model")
        return Answer(text="ok"), SimpleNamespace(usage=None)

    ctx["monkeypatch"].setattr(llm, "_send", refusing_tools)
    ctx["monkeypatch"].setattr(llm, "_TOOLS_REFUSED", set())
    assert ctx["call"]("bob", ctx["ids"]["reef"]).text == "ok"  # anthropic/... starts with tools
    assert modes == ["tools", "json_schema"]
    ctx["call"]("bob", ctx["ids"]["reef"])
    assert modes[-1] == "json_schema"  # remembered: no second refusal


def test_a_refusal_by_the_providers_safety_filter_says_so_plainly(ctx):
    def refusing(_kwargs):
        raise RuntimeError("litellm.BadRequestError: OpenAIException - Your request was flagged by our safety system.")

    ctx["monkeypatch"].setattr(llm, "_send", refusing)
    with pytest.raises(HTTPException) as refused:
        ctx["call"]("solo")

    assert refused.value.status_code == 422 and refused.value.detail == llm.REFUSED_MESSAGE
    [row] = _calls(ctx)
    assert row.succeeded is False and "safety system" in row.error


def test_an_answer_cut_short_at_the_output_limit_still_counts_its_tokens_and_cost(ctx):
    from instructor.core.exceptions import IncompleteOutputException

    def cut_short(_kwargs):
        completion = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=4096))
        raise IncompleteOutputException(last_completion=completion)

    ctx["monkeypatch"].setattr(llm, "_send", cut_short)
    with pytest.raises(HTTPException):
        ctx["call"]("solo")

    [row] = _calls(ctx)
    assert (row.succeeded, row.input_tokens, row.output_tokens) == (False, 1200, 4096)
    assert row.cost_usd and row.cost_usd > 0


def test_retries_report_their_total_ahead_of_the_last_completion(ctx):
    def retried(_kwargs):
        error = RuntimeError("gave up after 3 attempts")
        error.total_usage = SimpleNamespace(prompt_tokens=3000, completion_tokens=900)
        error.last_completion = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=300))
        raise error

    ctx["monkeypatch"].setattr(llm, "_send", retried)
    with pytest.raises(HTTPException):
        ctx["call"]("solo")

    [row] = _calls(ctx)
    assert (row.input_tokens, row.output_tokens) == (3000, 900)


def test_a_model_without_a_price_is_logged_without_a_cost(ctx):
    session = ctx["Session"]()
    session.query(Credentials).filter_by(username="bob").one().model = "hosted_vllm/our-own-model"
    session.commit()
    session.close()

    ctx["call"]("bob", ctx["ids"]["reef"])

    [row] = _calls(ctx)
    assert row.input_tokens == 1000 and row.cost_usd is None


# -- Switches ----------------------------------------------------------------------

def test_a_dataset_with_llms_switched_off_refuses_before_any_call(ctx):
    session = ctx["Session"]()
    session.get(Datasets, ctx["ids"]["reef"]).disabled_ai_tools = "llm"
    session.commit()
    caller = AuthenticatedUser.from_query(session.query(Users).filter_by(username="bob").one())
    config, reason = llm.availability(caller, session, ctx["ids"]["reef"])
    session.close()

    assert config is None and reason == llm.LLM_OFF_MESSAGE
    with pytest.raises(HTTPException) as refused:
        ctx["call"]("bob", ctx["ids"]["reef"])
    assert refused.value.status_code == 403
    assert ctx["sent"] == [] and _calls(ctx) == []


def test_no_key_anywhere_is_a_503(ctx):
    session = ctx["Session"]()
    session.query(InstanceSettings).filter_by(key="llm_api_key").delete()
    session.commit()
    session.close()

    with pytest.raises(HTTPException) as refused:
        ctx["call"]("solo")
    assert refused.value.status_code == 503


def test_images_are_only_sent_for_a_dataset_that_allows_them(ctx):
    reef = ctx["ids"]["reef"]
    with_image = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                               llm.image_part(b"\x89PNG")]}]

    for dataset_id in (None, reef):
        with pytest.raises(HTTPException) as refused:
            ctx["call"]("bob", dataset_id, messages=with_image)
        assert refused.value.status_code == 403
    assert ctx["sent"] == []

    session = ctx["Session"]()
    session.get(Datasets, reef).llm_images_allowed = True
    session.commit()
    session.close()
    ctx["call"]("bob", reef, messages=with_image)

    [row] = _calls(ctx)
    assert row.image_count == 1
    assert ctx["sent"][0]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_the_llm_switch_is_a_known_ai_tool():
    assert ai_tools.validate(["llm"]) == {ai_tools.AiTool.LLM}


# -- Usage summaries ---------------------------------------------------------------

def _spend(ctx):
    reef = ctx["ids"]["reef"]
    ctx["call"]("bob", reef)                                # bob's personal key
    ctx["call"]("ann", reef)                                # Lab's key
    ctx["call"]("ann", reef, feature="test.other")          # Lab's key
    ctx["call"]("solo")                                     # the instance's key


def test_an_account_sees_all_its_own_calls(ctx):
    _spend(ctx)

    usage = ctx["as"]("ann").get("/auth/llm-usage").json()["usage"]

    assert usage["totals"]["calls"] == 2
    assert usage["totals"]["input_tokens"] == 2000
    assert {row["key"] for row in usage["by_feature"]} == {"test.ask", "test.other"}
    assert "by_user" not in usage


def test_an_organisation_sees_only_what_its_key_paid_for(ctx):
    _spend(ctx)
    lab = ctx["ids"]["lab"]

    assert ctx["as"]("bob").get(f"/organizations/{lab}/llm-usage").status_code == 403
    usage = ctx["as"]("ann").get(f"/organizations/{lab}/llm-usage").json()["usage"]

    assert usage["totals"]["calls"] == 2  # not bob's call on his personal key
    assert usage["by_user"] == [{**usage["totals"], "key": "ann"}]


def test_the_instance_admins_see_only_what_the_instance_key_paid_for(ctx):
    _spend(ctx)

    assert ctx["as"]("ann").get("/admin/llm-usage").status_code == 403
    usage = ctx["as"]("root").get("/admin/llm-usage").json()["usage"]

    assert usage["totals"]["calls"] == 1
    assert usage["totals"]["unpriced_calls"] == 0
    assert [row["key"] for row in usage["by_user"]] == ["solo"]
    assert usage["totals"]["cost_usd"] > 0


def test_the_window_is_bounded(ctx):
    assert ctx["as"]("ann").get("/auth/llm-usage?days=0").status_code == 422
    assert ctx["as"]("ann").get("/auth/llm-usage?days=366").status_code == 422
