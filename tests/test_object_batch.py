"""The data manager's batch actions on selected objects: accept, send back, remove."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.database import get_session
from app.database.contours import Contours
from app.database.rejections import AnnotationRejections
from app.database.users import Users
from app.routes.general.object_batch import router
from app.schemas.auth_user import AuthenticatedUser
from app.services.auth import get_current_user
from app.services.database_access import annotation_history as history_db
from tests.test_scene_graph_routes import ctx  # noqa: F401 (fixture)


@pytest.fixture
def client(ctx):  # noqa: F811
    Session = ctx["Session"]
    app = FastAPI()
    app.include_router(router)
    current = {"username": "curator"}

    def session():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    def user():
        s = Session()
        try:
            return AuthenticatedUser.from_query(s.query(Users).filter_by(username=current["username"]).one())
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[get_current_user] = user
    http = TestClient(app)

    def as_user(name):
        current["username"] = name
        return http

    return as_user


def _url(ctx, action):  # noqa: F811
    return f"/datasets/{ctx['dataset_id']}/objects/{action}"


def test_a_reviewer_accepts_a_selection(client, ctx):  # noqa: F811
    both = [ctx["ann_contour"], ctx["curator_contour"]]
    response = client("curator").post(_url(ctx, "approve"), json={"contour_ids": both})
    assert response.status_code == 200, response.text
    body = response.json()
    assert ctx["ann_contour"] in body["approved"] and sorted(body["approved"] + body["skipped"]) == sorted(both)
    assert client("ann").post(_url(ctx, "approve"), json={"contour_ids": both}).status_code == 403


def test_objects_of_another_dataset_are_refused(client, ctx):  # noqa: F811
    assert client("curator").post(_url(ctx, "approve"), json={"contour_ids": [99999]}).status_code == 404


def test_a_selection_is_sent_back_with_one_reason(client, ctx):  # noqa: F811
    response = client("curator").post(_url(ctx, "send-back"), json={
        "contour_ids": [ctx["ann_contour"], ctx["curator_contour"]], "reason": "bad_outline"})
    assert response.status_code == 200, response.text
    s = ctx["Session"]()
    rejected = {r.contour_id for r in s.query(AnnotationRejections).all()}
    s.close()
    assert rejected == {ctx["ann_contour"], ctx["curator_contour"]}
    other = client("curator").post(_url(ctx, "send-back"), json={"contour_ids": [ctx["ann_contour"]], "reason": "other"})
    assert other.status_code == 422


def test_removing_skips_others_objects_and_can_be_undone(client, ctx):  # noqa: F811
    response = client("ann").post(_url(ctx, "delete"), json={
        "contour_ids": [ctx["ann_contour"], ctx["curator_contour"]]})
    assert response.status_code == 200, response.text
    assert response.json() == {"success": True, "deleted_ids": [ctx["ann_contour"]],
                               "skipped": [ctx["curator_contour"]]}
    s = ctx["Session"]()
    assert s.get(Contours, ctx["ann_contour"]) is None
    history_db.undo(ctx["mask_id"], "ann", s)
    assert s.get(Contours, ctx["ann_contour"]) is not None
    s.close()


def test_a_saved_selection_scopes_the_quantification(client, ctx):  # noqa: F811
    import asyncio
    from app.services import quantification_scope
    from app.services.database_access.datasets import get_dataset_as_df

    saved = client("ann").post(f"/datasets/{ctx['dataset_id']}/selections",
                               json={"contour_ids": [ctx["ann_contour"]]})
    assert saved.status_code == 201, saved.text
    body = saved.json()
    assert body["touched_image_ids"] == [ctx["image_id"]]
    assert client("ann").get(f"/datasets/{ctx['dataset_id']}/selections/{body['id']}").json()["contour_ids"] == \
        [ctx["ann_contour"]]

    s = ctx["Session"]()
    ids = quantification_scope.objects_of_selection(s, ctx["dataset_id"], body["id"])
    assert ids == [ctx["ann_contour"]]
    whole = asyncio.run(get_dataset_as_df(ctx["dataset_id"], False, False, s))
    with quantification_scope.only_objects(ids):
        scoped = asyncio.run(get_dataset_as_df(ctx["dataset_id"], False, False, s))
    s.close()
    assert len(whole) == 2 and list(scoped["contour_id"]) == [ctx["ann_contour"]]


def test_an_image_in_a_selection_stands_for_its_objects(client, ctx):  # noqa: F811
    from app.services import quantification_scope
    saved = client("ann").post(f"/datasets/{ctx['dataset_id']}/selections",
                               json={"image_ids": [ctx["image_id"]]}).json()
    s = ctx["Session"]()
    assert quantification_scope.objects_of_selection(s, ctx["dataset_id"], saved["id"]) == \
        sorted([ctx["ann_contour"], ctx["curator_contour"]])
    s.close()
    assert client("ann").post(f"/datasets/{ctx['dataset_id']}/selections", json={}).status_code == 422
