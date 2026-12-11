"""The setup assistant: facts, turns, the proposal view and applying it.

The fixture: account ann ("Ann"), dataset "Reef" with two .tif images, a `treatment`
metadata column, and a label "Coral Fragment" that came with imported annotations.
``llm._send`` is replaced, so no provider is called.
"""
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import database, get_session, import_models
from app.database.dataset_members import DatasetMembers
from app.database.dataset_metadata_keys import DatasetMetadataKeys
from app.database.datasets import Datasets
from app.database.derived_metrics import DerivedMetrics
from app.database.image_metadata import ImageMetadata
from app.database.images import Images
from app.database.instance_settings import InstanceSettings
from app.database.labels import Labels
from app.database.quantification_profiles import QuantificationProfiles
from app.database.setup_chat import SetupChatMessages
from app.database.users import Users
from app.routes.general.setup_assistant import router
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.setup_assistant import AssistantTurn
from app.services import llm, secrets, setup_assistant
from app.services import settings as settings_service
from app.services.auth import get_current_user

import_models()

PLAN = {
    "labels": [{"name": "Coral Fragment",
                "attributes": [{"name": "bleached", "value_type": "boolean"}],
                "children": [{"name": "Polyp"}]}],
    "measurements": [
        {"name": "Fragment size", "subject": "Coral Fragment", "quantity": {"kind": "metric", "metric": "area"},
         "group_by": ["treatment"]},
        {"name": "Polyp density", "subject": "Coral Fragment",
         "quantity": {"kind": "ratio", "numerator": {"kind": "count", "label": "Polyp"},
                      "denominator": {"kind": "metric", "metric": "area"}}, "group_by": ["treatment"]},
        {"name": "Colour", "subject": "Coral Fragment", "quantity": {"kind": "metric", "metric": "mean_color_lab"},
         "requested": False},
    ],
}


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_service, "_ENV_SNAPSHOT", {})
    for variable in ("LABEL_SPACE_LLM_API_KEY", "LABEL_SPACE_LLM_MODEL", "LABEL_SPACE_LLM_API_BASE"):
        monkeypatch.delenv(variable, raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'assistant.db'}")
    database.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add_all([Users(username="ann", hashed_password="x", display_name="Ann"),
                Users(username="bob", hashed_password="x")])
    reef = Datasets(name="Reef", dataset_type="image", folder_path=str(tmp_path), created_by="ann")
    db.add(reef)
    db.flush()
    db.add_all([
        DatasetMembers(dataset_id=reef.id, username="ann", role="owner", extra_permissions=[],
                       denied_permissions=[], granted_by="ann"),
        DatasetMembers(dataset_id=reef.id, username="bob", role="annotator", extra_permissions=[],
                       denied_permissions=[], granted_by="ann"),
    ])
    for index, treatment in enumerate(["control", "heat"]):
        path = tmp_path / f"frag_{index}.tif"
        Image.new("RGB", (40, 30), (200, 100, 50)).save(path)
        image = Images(dataset_id=reef.id, file_name=path.name, file_path=str(path), thumbnail_file_path=str(path),
                       width=40, height=30, color_mode="RGB")
        db.add(image)
        db.flush()
        db.add(ImageMetadata(image_id=image.id, key="treatment", value=treatment))
    db.add(DatasetMetadataKeys(dataset_id=reef.id, key="treatment", value_type="categorical"))
    db.add(Labels(dataset_id=reef.id, name="Coral Fragment", value=1))
    db.add_all([InstanceSettings(key="llm_api_key", value=secrets.encrypt("sk-instance")),
                InstanceSettings(key="llm_model", value="openai/gpt-4o")])
    db.commit()
    dataset_id = reef.id
    db.close()

    sent, answers = [], []

    def fake_send(kwargs):
        sent.append(kwargs)
        turn = answers.pop(0) if answers else {"reply": "Noted."}
        return (AssistantTurn.model_validate(turn, context=kwargs["context"]),
                SimpleNamespace(usage=SimpleNamespace(prompt_tokens=500, completion_tokens=100)))

    monkeypatch.setattr(llm, "_send", fake_send)
    monkeypatch.setattr(setup_assistant, "_model_catalog", lambda db, dataset_id: [])

    app = FastAPI()
    app.include_router(router)
    caller = {"username": "ann"}

    def override_session():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user(session=Depends(override_session)):
        return AuthenticatedUser.from_query(session.query(Users).filter_by(username=caller["username"]).one())

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_current_user] = override_user
    client = TestClient(app)

    def as_caller(username):
        caller["username"] = username
        return client

    yield SimpleNamespace(http=as_caller, sent=sent, answers=answers, Session=Session, id=dataset_id)
    engine.dispose()


def _post(ctx, content="", share_images=False):
    return ctx.http("ann").post(f"/datasets/{ctx.id}/assistant/messages",
                                json={"content": content, "share_images": share_images})


def test_the_assistant_opens_with_what_the_server_knows_and_without_images(ctx):
    ctx.answers.append({"reply": "Hello Ann! Coral fragments, I think. I have not seen any image.",
                        "description": "Photos of coral fragments, control vs. heat.", "wants_image": True,
                        "suggestions": ["Show one image"]})

    state = _post(ctx).json()

    assert (state["model"], state["key_source"]) == ("openai/gpt-4o", "instance")
    [greeting] = state["messages"]
    assert (greeting["role"], greeting["wants_image"], greeting["suggestions"]) == ("assistant", True, ["Show one image"])
    assert state["proposal"]["description"] == "Photos of coral fragments, control vs. heat."
    intro = ctx.sent[0]["messages"][1]["content"]
    assert "The user's name: Ann" in intro and ".tif x2" in intro
    assert "- treatment (categorical): control, heat" in intro or "- treatment (categorical): heat, control" in intro
    assert "Coral Fragment" in intro and "- area: Area" in intro
    assert ctx.sent[0]["messages"][-1]["content"] == "(The user opened the chat. Start the conversation.)"


def test_a_plan_comes_back_checked_with_calibrations_and_models(ctx, monkeypatch):
    polyp_model = SimpleNamespace(registry_key="polyp-net", name="PolypNet", classes=[SimpleNamespace(name="polyp")],
                                  input_contract=SimpleNamespace(conditioning=SimpleNamespace(kind="none")))
    sam = SimpleNamespace(registry_key="sam3", name="SAM 3", classes=[],
                          input_contract=SimpleNamespace(conditioning=SimpleNamespace(kind="concept_text")))
    monkeypatch.setattr(setup_assistant, "_model_catalog", lambda db, dataset_id: [polyp_model, sam])
    _post(ctx)
    ctx.answers.append({"reply": "Here is a proposal.", "plan": PLAN})

    proposal = _post(ctx, "We want to know if heat changes size and polyp density.").json()["proposal"]

    assert [c["status"] for c in proposal["checks"]] == ["available", "available", "available"]
    scale = next(c for c in proposal["calibrations"] if c["kind"] == "scale")
    assert "area" in scale["metrics"] and (scale["done"], scale["total"]) == (0, 2)
    tiers = {m["label"]: (m["tier"], m["registry_key"]) for m in proposal["models"]}
    assert tiers == {"Coral Fragment": ("text_prompt", "sam3"), "Polyp": ("ready", "polyp-net")}
    # The history goes back to the LLM, the proposal stays when a turn does not change it.
    ctx.answers.append({"reply": "Sure."})
    state = _post(ctx, "Thanks").json()
    assert state["proposal"]["plan"]["measurements"][0]["name"] == "Fragment size"
    assert [m["role"] for m in ctx.sent[-1]["messages"][2:]] == ["assistant", "user", "assistant", "user"]


def test_images_go_to_the_llm_only_when_the_dataset_allows_it(ctx):
    _post(ctx)
    assert _post(ctx, share_images=True).status_code == 403

    session = ctx.Session()
    session.get(Datasets, ctx.id).llm_images_allowed = True
    session.commit()
    session.close()
    state = _post(ctx, "Here you go", share_images=True).json()

    user_message = [m for m in state["messages"] if m["role"] == "user"][-1]
    assert len(user_message["image_ids"]) == 2
    parts = ctx.sent[-1]["messages"][-1]["content"]
    assert [p["type"] for p in parts].count("image_url") == 2
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_an_empty_message_after_the_greeting_is_refused(ctx):
    _post(ctx)
    assert _post(ctx, "   ").status_code == 422


def test_applying_merges_labels_and_adds_measurements_once(ctx):
    _post(ctx)
    ctx.answers.append({"reply": "Proposal.", "plan": PLAN, "description": "Coral fragments under heat stress."})
    _post(ctx, "Heat stress study.")
    url = f"/datasets/{ctx.id}/assistant/apply"

    result = ctx.http("ann").post(url, json={"sections": ["description", "labels", "measurements"]}).json()

    assert (result["description"], result["labels_created"]) == (True, 1)  # Coral Fragment existed
    assert result["metrics_added"] == [] or "area" in result["metrics_added"]
    assert result["derived_created"] == ["Polyp density"]
    session = ctx.Session()
    labels = {label.name: label for label in session.query(Labels).filter_by(dataset_id=ctx.id)}
    assert labels["Polyp"].parent_id == labels["Coral Fragment"].id
    assert session.get(Datasets, ctx.id).description == "Coral fragments under heat stress."
    profile = session.query(QuantificationProfiles).filter_by(dataset_id=ctx.id, is_default=True).one()
    keys = [entry["metric_key"] for entry in profile.entries]
    assert "area" in keys and "mean_color_lab" not in keys  # suggested, not chosen by default
    [formula] = session.query(DerivedMetrics).filter_by(dataset_id=ctx.id).all()
    assert formula.label_ids == [labels["Coral Fragment"].id]
    assert formula.expression["left"]["label_ids"] == [labels["Polyp"].id]
    session.close()

    again = ctx.http("ann").post(url, json={"sections": ["labels", "measurements"], "measurements": [1, 2]}).json()
    assert again["labels_created"] == 0 and again["derived_created"] == []
    assert "already has 'polyp_density'" in again["problems"][0]
    assert again["metrics_added"] == ["mean_color_lab"]
    session = ctx.Session()
    events = [m.content for m in session.query(SetupChatMessages).filter_by(role="event")]
    session.close()
    assert len(events) == 2 and events[0].startswith("Applied the description")


def test_an_annotator_cannot_use_the_assistant(ctx):
    assert ctx.http("bob").get(f"/datasets/{ctx.id}/assistant").status_code == 403


def test_a_curator_denied_the_images_cannot_use_the_assistant(ctx):
    """The chat sends file names and metadata to the LLM: label rights alone are not enough."""
    session = ctx.Session()
    session.add(Users(username="cid", hashed_password="x"))
    session.add(DatasetMembers(dataset_id=ctx.id, username="cid", role="curator", extra_permissions=[],
                               denied_permissions=["image.read"], granted_by="ann"))
    session.commit()
    session.close()

    http = ctx.http("cid")
    assert http.get(f"/datasets/{ctx.id}/assistant").status_code == 403
    assert http.post(f"/datasets/{ctx.id}/assistant/messages",
                     json={"content": "hi", "share_images": False}).status_code == 403
    assert http.post(f"/datasets/{ctx.id}/assistant/apply", json={"sections": ["description"]}).status_code == 403
    assert ctx.sent == []


def test_model_proposals_prefer_a_model_that_knows_the_label():
    options = [SimpleNamespace(registry_key="k", name="K", classes=[SimpleNamespace(name="Cell")],
                               input_contract=SimpleNamespace(conditioning=SimpleNamespace(kind="none")))]
    proposals = setup_assistant.model_proposals(["cell", "Nucleus"], options)
    assert [(p.label, p.tier) for p in proposals] == [("cell", "ready"), ("Nucleus", "manual")]


def test_applied_parts_read_as_applied_until_the_assistant_changes_them(ctx):
    _post(ctx)
    ctx.answers.append({"reply": "Proposal.", "plan": PLAN, "description": "Coral fragments under heat stress."})
    before = _post(ctx, "Heat stress study.").json()
    assert before["proposal"]["applied"] == {"description": False, "labels": False,
                                             "measurements": [False, False, False]}
    by_id = {item["id"]: item for item in before["checklist"]}
    assert by_id["images"]["status"] == "done" and by_id["metadata"]["status"] == "done"
    assert by_id["measurements"]["detail"] == "0 of 2 applied"
    assert by_id["annotations"]["status"] == "unavailable"

    ctx.http("ann").post(f"/datasets/{ctx.id}/assistant/apply",
                         json={"sections": ["description", "labels", "measurements"]})
    after = ctx.http("ann").get(f"/datasets/{ctx.id}/assistant").json()
    assert after["proposal"]["applied"] == {"description": True, "labels": True,
                                            "measurements": [True, True, False]}
    by_id = {item["id"]: item for item in after["checklist"]}
    assert (by_id["description"]["status"], by_id["labels"]["status"], by_id["measurements"]["status"]) == \
        ("done", "done", "done")
    assert by_id["calibrations"]["status"] == "todo"  # area needs a scale; no image has one

    # The assistant changes the description: it is no longer the applied one.
    ctx.answers.append({"reply": "Updated.", "description": "Coral fragments, four tanks."})
    changed = _post(ctx, "There were four tanks.").json()
    assert changed["proposal"]["applied"]["description"] is False
    assert changed["proposal"]["applied"]["labels"] is True


def test_the_prompt_says_which_files_the_user_can_attach():
    assert "metadata CSV" in setup_assistant._SYSTEM_PROMPT and ".txt" in setup_assistant._SYSTEM_PROMPT
