"""Annotation preparation: checking and compiling a proposal, and the propose route.

The worked example is the coral one: fragments with polyps, a bleached attribute, and a
`treatment` metadata column. The LLM is never called: ``llm._send`` is replaced.
"""
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import database, get_session, import_models
from app.database.instance_settings import InstanceSettings
from app.database.llm_calls import LlmCalls
from app.database.users import Users
from app.routes.services import annotation_plan_router
from app.schemas.annotation_plan import PlanDraft
from app.schemas.auth_user import AuthenticatedUser
from app.services import annotation_plan, derived_metrics, llm, secrets
from app.services import settings as settings_service
from app.services.auth import get_current_user

import_models()

CORAL_LABELS = [{
    "name": "Coral Fragment",
    "attributes": [{"name": "bleached", "value_type": "boolean"},
                   {"name": "species", "value_type": "categorical", "options": ["Acropora", "Pocillopora"]}],
    "children": [{"name": "Polyp"}],
}]


def _plan(*measurements, labels=None) -> PlanDraft:
    return PlanDraft.model_validate({"labels": labels or CORAL_LABELS, "measurements": list(measurements)})


AREA = {"name": "Fragment size", "subject": "Coral Fragment",
        "quantity": {"kind": "metric", "metric": "area"}, "group_by": ["treatment"]}
DENSITY = {"name": "Polyp density", "subject": "Coral Fragment",
           "quantity": {"kind": "ratio", "numerator": {"kind": "count", "label": "Polyp"},
                        "denominator": {"kind": "metric", "metric": "area"}},
           "group_by": ["treatment"], "rationale": "Polyps per area."}
BLEACHED = {"name": "Bleached share", "subject": "Coral Fragment",
            "quantity": {"kind": "attribute", "attribute": "bleached"}, "aggregate": "share",
            "group_by": ["treatment", "species"]}


TREATMENT = {"treatment": "categorical"}


def _metrics():
    return annotation_plan._catalog()


# -- The check -----------------------------------------------------------------------

def test_the_coral_example_compiles_into_profile_metrics_and_a_density_formula():
    checks = annotation_plan.check(_plan(AREA, DENSITY, BLEACHED), {"treatment": "categorical", "date": "date"})

    assert [c.status for c in checks] == ["available", "available", "available"]
    assert checks[0].compiled.metrics == ["area"]
    assert any("scale" in note for note in checks[0].notes)

    [density] = checks[1].compiled.derived
    assert density.key == "polyp_density" and density.label_names == ["Coral Fragment"]
    assert density.expression == {
        "type": "binary", "op": "/",
        "left": {"type": "rollup", "scope": "children", "agg": "count", "label_names": ["Polyp"]},
        "right": {"type": "metric", "metric": "area"},
    }
    # An attribute is recorded by annotators; nothing is computed for it.
    assert checks[2].compiled.metrics == [] and checks[2].compiled.derived == []


def test_the_compiled_formula_is_a_valid_derived_metric_once_labels_have_ids():
    [_, density] = annotation_plan.check(_plan(AREA, DENSITY), TREATMENT)
    expression = annotation_plan._with_label_ids(density.compiled.derived[0].expression,
                                                 {"polyp": 7, "coral fragment": 3})
    definition = derived_metrics.DerivedMetricDefinition(
        key="polyp_density", name="Polyp density", label_ids=[3], expression=expression)
    [resolved], _ = derived_metrics.resolve_definitions([(None, definition)], {3, 7})
    assert resolved.problems == []


def test_a_group_by_key_the_data_lacks_makes_it_needs_metadata():
    [check] = annotation_plan.check(_plan({**AREA, "group_by": ["tank"]}), TREATMENT)
    assert (check.status, check.missing_metadata) == ("needs_metadata", ["tank"])


def test_an_attribute_of_the_subject_is_a_valid_group_by_without_metadata():
    [check] = annotation_plan.check(_plan({**AREA, "group_by": ["species"]}), {})
    assert check.status == "available"


def test_a_count_of_a_deeper_part_uses_descendants():
    labels = [{"name": "Colony", "children": [{"name": "Branch", "children": [{"name": "Tip"}]}]}]
    [check] = annotation_plan.check(_plan(
        {"name": "Tips", "subject": "Colony", "quantity": {"kind": "count", "label": "Tip"}}, labels=labels), {})
    assert check.compiled.derived[0].expression["scope"] == "descendants"


def test_derived_keys_do_not_collide_with_each_other_or_builtins():
    first = {**DENSITY, "name": "Area"}
    second = {**DENSITY, "name": "area!"}
    checks = annotation_plan.check(_plan(first, second), TREATMENT)
    keys = [c.compiled.derived[0].key for c in checks]
    assert len(set(keys)) == 2 and "area" not in keys


@pytest.mark.parametrize("name", ["Meta density", "attr: polyps per area", "Rel. density"])
def test_a_name_that_slugs_to_a_reserved_prefix_still_gets_a_key(name):
    [check] = annotation_plan.check(_plan({**DENSITY, "name": name}), TREATMENT)
    [definition] = check.compiled.derived
    assert definition.key.startswith("m_") and derived_metrics.check_key_available(definition.key, ()) == []


@pytest.mark.parametrize("value_type", ["number", "date", "text"])
def test_grouping_by_a_metadata_column_that_is_not_a_category_is_not_supported(value_type):
    [check] = annotation_plan.check(_plan({**AREA, "group_by": ["tank"]}), {"tank": value_type})
    assert check.status == "not_supported"
    assert value_type in check.problems[0] and "tank" in check.problems[0]


def test_grouping_by_a_number_attribute_is_not_supported():
    labels = [{"name": "Coral Fragment", "attributes": [{"name": "depth", "value_type": "number"}]}]
    [check] = annotation_plan.check(_plan({**AREA, "group_by": ["depth"]}, labels=labels), {})
    assert check.status == "not_supported"


def test_a_yes_no_metadata_column_is_a_valid_group_by():
    [check] = annotation_plan.check(_plan({**AREA, "group_by": ["fed"]}), {"fed": "boolean"})
    assert check.status == "available"


# -- What the LLM must fix -------------------------------------------------------------

@pytest.mark.parametrize("measurement, problem", [
    ({**AREA, "quantity": {"kind": "metric", "metric": "volume"}}, "not in the metric catalog"),
    ({**AREA, "subject": "Reef"}, "subject 'Reef' is not in labels"),
    ({**AREA, "quantity": {"kind": "count", "label": "Coral Fragment"}, "subject": "Polyp"}, "must be nested"),
    ({**AREA, "quantity": {"kind": "attribute", "attribute": "colour"}}, "has no attribute 'colour'"),
    ({**AREA, "aggregate": "share"}, "'share' needs an attribute"),
    ({**DENSITY, "quantity": {"kind": "ratio", "numerator": {"kind": "metric", "metric": "mean_color_lab"},
                              "denominator": {"kind": "metric", "metric": "area"}}}, "several components"),
])
def test_broken_references_are_reported(measurement, problem):
    problems = annotation_plan.reference_problems(_plan(measurement), _metrics())
    assert any(problem in p for p in problems), problems


def test_label_limits_and_duplicate_names_are_reported():
    labels = [{"name": "A", "children": [{"name": "B", "children": [{"name": "a"}]}]}]
    problems = annotation_plan.reference_problems(_plan(labels=labels), _metrics(), max_depth=2, max_labels=2)
    assert any("unique" in p for p in problems)
    assert any("deeper than 2" in p for p in problems)
    assert any("more than 2 labels" in p for p in problems)


def test_the_validator_only_checks_with_a_context_so_the_llm_can_retry():
    broken = {"labels": CORAL_LABELS, "measurements": [{**AREA, "quantity": {"kind": "metric", "metric": "volume"}}]}
    assert PlanDraft.model_validate(broken)  # no context: a stored or echoed plan is not re-checked
    with pytest.raises(ValidationError, match="volume"):
        PlanDraft.model_validate(broken, context={"metrics": _metrics()})


# -- The route -----------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_service, "_ENV_SNAPSHOT", {})
    for variable in ("LABEL_SPACE_LLM_API_KEY", "LABEL_SPACE_LLM_MODEL", "LABEL_SPACE_LLM_API_BASE"):
        monkeypatch.delenv(variable, raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'plan.db'}")
    database.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add(Users(username="ann", hashed_password="x", global_role="admin"))
    db.add_all([InstanceSettings(key="llm_api_key", value=secrets.encrypt("sk-instance")),
                InstanceSettings(key="llm_model", value="openai/gpt-4o")])
    db.commit()
    db.close()

    sent = []

    def fake_send(kwargs):
        sent.append(kwargs)
        plan = PlanDraft.model_validate({"labels": CORAL_LABELS, "measurements": [AREA, DENSITY]},
                                        context=kwargs["context"])
        return plan, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=900, completion_tokens=300))

    monkeypatch.setattr(llm, "_send", fake_send)

    app = FastAPI()
    app.include_router(annotation_plan_router.router)

    def override_session():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user(session=Depends(override_session)):
        return AuthenticatedUser.from_query(session.query(Users).filter_by(username="ann").one())

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_current_user] = override_user
    yield SimpleNamespace(http=TestClient(app), sent=sent, Session=Session)
    engine.dispose()


def test_propose_sends_the_goal_metadata_and_catalog_and_returns_checked_measurements(client):
    response = client.http.post("/annotation_plan/propose", json={
        "description": "Coral fragments from a heat-stress experiment. Does heat change size and polyp density?",
        "metadata": [{"key": "treatment", "value_type": "categorical", "samples": ["control", "heat"]}],
    })

    assert response.status_code == 200, response.text
    body = response.json()
    assert [c["status"] for c in body["checks"]] == ["available", "available"]
    assert body["checks"][1]["compiled"]["derived"][0]["key"] == "polyp_density"

    [sent] = client.sent
    message = sent["messages"][1]["content"]
    assert "heat-stress" in message and "- treatment (categorical): control, heat" in message
    assert "- area: Area" in message and "n_children" not in message
    assert sent["context"]["max_labels"] == 30 and "area" in sent["context"]["metrics"]

    session = client.Session()
    [call] = session.query(LlmCalls).all()
    session.close()
    assert (call.feature, call.input_tokens) == ("annotation_plan.propose", 900)


def test_refine_sends_the_current_plan_and_the_instruction(client):
    current = {"labels": CORAL_LABELS, "measurements": [AREA]}
    response = client.http.post("/annotation_plan/refine", json={
        "description": "Coral fragments.", "current_plan": current, "message": "Also count the polyps.",
    })

    assert response.status_code == 200, response.text
    message = client.sent[0]["messages"][1]["content"]
    assert "Also count the polyps." in message and '"Fragment size"' in message


# -- The description is the stored record of the goal --------------------------------

def test_a_long_description_is_accepted_in_the_create_body(tmp_path, monkeypatch):
    from app.database.datasets import Datasets
    from app.routes.general import datasets as datasets_routes
    from app.services.database_access import datasets as datasets_db

    monkeypatch.setattr(datasets_db, "DATASETS_DIR", str(tmp_path))
    engine = create_engine(f"sqlite:///{tmp_path / 'create.db'}")
    database.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    session.add(Users(username="ann", hashed_password="x", global_role="admin"))
    session.commit()
    session.close()

    app = FastAPI()
    app.include_router(datasets_routes.router)

    def override_session():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser.from_query(
        Session().query(Users).filter_by(username="ann").one())
    http = TestClient(app)
    goal = "Coral fragments from a heat-stress experiment. " * 60  # about 2900 characters

    created = http.post("/datasets/create", params={"name": "Reef", "dataset_type": "image"},
                        json={"description": goal})
    too_long = http.post("/datasets/create", params={"name": "Reef 2", "dataset_type": "image"},
                         json={"description": "x" * 4001})

    assert created.status_code == 200, created.text
    session = Session()
    assert session.get(Datasets, created.json()["dataset_id"]).description == goal.strip()
    session.close()
    assert too_long.status_code == 422
    engine.dispose()
