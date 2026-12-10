"""Text to object query: the draft's checks, compiling names to ids, and the route.

The provider is faked at ``llm._send``; what is checked is what IQUANA does around it:
the vocabulary the model is shown, that every name it answers is checked, that the
result is a runnable query and that a dataset with LLMs off sends nothing.
"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.database import get_session
from app.database.datasets import Datasets
from app.database.instance_settings import InstanceSettings
from app.database.llm_calls import LlmCalls
from app.database.users import Users
from app.schemas.auth_user import AuthenticatedUser
from app.services import llm, secrets
from app.services import settings as settings_service
from app.services.auth import get_current_user
from app.services.object_query import query_page
from app.services.object_query_llm import ObjectQueryDraft, compile_draft, draft_problems, vocabulary
from tests.test_object_retrieval import corals  # noqa: F401 (fixture)
from tests.test_scene_graph import ANN, _species, db, world  # noqa: F401 (fixtures)


@pytest.fixture
def reef(db, world, corals):  # noqa: F811
    """The corals of test_object_retrieval, with species set on the two big fragments."""
    from app.services.database_access import scene_graph as graph_db
    species = _species(db, world)
    graph_db.set_attribute_values(db, world["dataset"].id, species.id, [corals["many"].id], "Acropora")
    graph_db.set_attribute_values(db, world["dataset"].id, species.id, [corals["few"].id], "Pocillopora")
    db.commit()
    return {**corals, "vocab": vocabulary(db, world["dataset"].id)}


def _draft(**fields):
    return {"paraphrase": "p", **fields}


def _fragments_of(world, species="acropora", polyps=2):
    return _draft(
        labels=[world["fragment"].name.upper()],
        conditions=[{"kind": "attribute", "name": "Species", "op": "eq", "value": species},
                    {"kind": "child_count", "name": world["polyp"].name, "op": "gte", "value": polyps}],
    )


# --------------------------------------------------------------------------- #
# Checking and compiling
# --------------------------------------------------------------------------- #
def test_names_compile_to_ids_and_canonical_spellings(db, world, reef):
    draft = ObjectQueryDraft.model_validate(_fragments_of(world), context={"vocabulary": reef["vocab"]})
    query = compile_draft(draft, reef["vocab"])

    assert query.label_ids == [world["fragment"].id]
    species, children = query.where
    assert (species.attribute, species.value) == ("species", "Acropora")
    assert children.child_count.label_ids == [world["polyp"].id] and children.value == 2.0


def test_the_validator_sends_unknown_names_back_with_what_exists(db, world, reef):
    vocab = reef["vocab"]
    with pytest.raises(ValidationError, match=r"no label 'Sponge'.*Coral fragment reef"):
        ObjectQueryDraft.model_validate(_draft(labels=["Sponge"]), context={"vocabulary": vocab})
    with pytest.raises(ValidationError, match=r"'Porites' is not a value of attribute 'Species'.*Acropora, Pocillopora"):
        ObjectQueryDraft.model_validate(_fragments_of(world, species="Porites"), context={"vocabulary": vocab})
    # Without a context (a stored or echoed draft) nothing is checked.
    assert ObjectQueryDraft.model_validate(_draft(labels=["Sponge"]))


@pytest.mark.parametrize("condition, problem", [
    ({"kind": "attribute", "name": "species", "op": "gt", "value": 3}, "needs a number, date or yes/no"),
    ({"kind": "metric", "name": "volume", "op": "gt", "value": 3}, "no metric 'volume'"),
    ({"kind": "metric", "name": "area", "op": "gt", "value": "big"}, "'big' is not a number"),
    ({"kind": "metric", "name": "mean_color_lab", "component": 5, "op": "gt", "value": 1}, "no component 5"),
    ({"kind": "child_count", "name": "Tentacle", "op": "gte", "value": 1}, "no label 'Tentacle'"),
    ({"kind": "child_count", "name": "any", "op": "set"}, "always set"),
    ({"kind": "metadata", "name": "depth", "op": "eq", "value": 1}, "no metadata key 'depth'"),
    ({"kind": "derived", "name": "cvi", "op": "gt", "value": 1}, "no derived metric 'cvi'"),
    ({"kind": "metric", "name": "area", "op": "cannot_tell"}, "attributes only"),
])
def test_conditions_that_do_not_fit_are_reported(db, world, reef, condition, problem):
    problems = draft_problems(ObjectQueryDraft.model_validate(_draft(conditions=[condition])), reef["vocab"])
    assert any(problem in p for p in problems), problems


def test_a_compiled_query_finds_the_right_objects(db, world, reef):
    draft = ObjectQueryDraft.model_validate(_fragments_of(world, polyps=3), context={"vocabulary": reef["vocab"]})
    page = query_page(db, world["dataset"].id, compile_draft(draft, reef["vocab"]), 10, 0)
    assert [item["id"] for item in page["items"]] == [reef["many"].id]


# --------------------------------------------------------------------------- #
# The route
# --------------------------------------------------------------------------- #
@pytest.fixture
def http(db, world, reef, monkeypatch):  # noqa: F811
    from app.routes.general.scene_graph import router

    monkeypatch.setattr(settings_service, "_ENV_SNAPSHOT", {})
    for variable in ("LABEL_SPACE_LLM_API_KEY", "LABEL_SPACE_LLM_MODEL", "LABEL_SPACE_LLM_API_BASE"):
        monkeypatch.delenv(variable, raising=False)
    db.query(Users).filter_by(username=ANN).one().global_role = "admin"
    db.add_all([InstanceSettings(key="llm_api_key", value=secrets.encrypt("sk-instance")),
                InstanceSettings(key="llm_model", value="openai/gpt-4o")])
    db.commit()
    Session = sessionmaker(bind=db.get_bind())
    answers, sent = [], []

    def fake_send(kwargs):
        sent.append(kwargs)
        draft = ObjectQueryDraft.model_validate(answers.pop(0), context=kwargs["context"])
        return draft, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=700, completion_tokens=120))

    monkeypatch.setattr(llm, "_send", fake_send)
    app = FastAPI()
    app.include_router(router)

    def session():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    def user():
        s = Session()
        try:
            return AuthenticatedUser.from_query(s.query(Users).filter_by(username=ANN).one())
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[get_current_user] = user
    url = f"/scene-graph/dataset/{world['dataset'].id}/objects/translate"
    return SimpleNamespace(client=TestClient(app), answers=answers, sent=sent, url=url, Session=Session)


def test_a_sentence_becomes_a_query_with_a_paraphrase(http, world, reef):
    http.answers.append({**_fragments_of(world, polyps=3),
                         "paraphrase": "Coral fragments of species Acropora with at least 3 polyps"})
    response = http.client.post(http.url, json={"text": "Acropora fragments with at least 3 polyps"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["paraphrase"].startswith("Coral fragments of species Acropora")
    assert body["query"]["label_ids"] == [world["fragment"].id]
    assert body["notes"] == []

    [sent] = http.sent
    message = sent["messages"][1]["content"]
    assert "- species (categorical): Acropora, Pocillopora" in message
    assert f"- {world['polyp'].name} (inside {world['fragment'].name})" in message
    assert "Request: Acropora fragments with at least 3 polyps" in message
    assert "n_children" not in message
    assert not any(isinstance(m["content"], list) for m in sent["messages"])   # no images

    s = http.Session()
    [call] = s.query(LlmCalls).all()
    assert (call.feature, call.dataset_id, call.image_count) == ("object_query.translate", world["dataset"].id, 0)
    s.close()


def test_what_the_dataset_lacks_comes_back_as_a_note(http, world, reef):
    http.answers.append(_draft(labels=[world["fragment"].name],
                               not_expressible=["This dataset has no species 'Porites astreoides'."]))
    body = http.client.post(http.url, json={"text": "Porites astreoides fragments"}).json()
    assert body["notes"] == ["This dataset has no species 'Porites astreoides'."]
    assert body["query"]["where"] == []


def test_the_current_query_is_shown_to_the_model_by_name(http, world, reef):
    http.answers.append(_fragments_of(world))
    current = {"label_ids": [world["fragment"].id],
               "where": [{"child_count": {"label_ids": [world["polyp"].id]}, "op": "gte", "value": 2}]}
    http.client.post(http.url, json={"text": "only Acropora", "current": current})
    message = http.sent[0]["messages"][1]["content"]
    assert f'"labels": ["{world["fragment"].name}"]' in message
    assert f'"name": "{world["polyp"].name}"' in message


def test_nothing_is_sent_when_the_dataset_has_llms_off(http, world, db):
    s = http.Session()
    s.get(Datasets, world["dataset"].id).disabled_ai_tools = "llm"
    s.commit()
    s.close()
    response = http.client.post(http.url, json={"text": "all fragments"})
    assert response.status_code == 403
    assert http.sent == []


def test_image_status_and_images_compile(db, world, reef):
    draft = ObjectQueryDraft.model_validate(_draft(conditions=[
        {"kind": "image_status", "name": "Calibrate", "op": "eq", "value": "Finished"},
        {"kind": "attribute", "name": "species", "op": "eq", "value": "Acropora"},
    ]), context={"vocabulary": reef["vocab"]})
    query = compile_draft(draft, reef["vocab"])
    assert query.label_ids == []         # images holding an Acropora fragment
    assert (query.where[0].image_status, query.where[0].value) == ("calibrate", "finished")


def test_image_status_problems_are_reported(db, world, reef):
    bad = [{"kind": "image_status", "name": "quality", "op": "eq", "value": "finished"},
           {"kind": "image_status", "name": "calibrate", "op": "eq", "value": "blocked"},
           {"kind": "image_status", "name": "review", "op": "gt", "value": "finished"}]
    problems = draft_problems(ObjectQueryDraft.model_validate(_draft(conditions=bad)), reef["vocab"])
    assert any("no status phase 'quality'" in p for p in problems)
    assert any("'blocked' is not a value" in p for p in problems)
    assert any("eq, ne or in" in p for p in problems)
