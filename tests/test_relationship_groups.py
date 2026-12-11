"""Relationships as hyperedges: groups of two or more objects, on one image or across
images, stored in the same table as edges."""
import asyncio

import pytest

from app.database.contours import Contours
from app.database.scene_graph import ObjectRelationships
from app.exceptions import InvalidSceneGraphError
from app.services.database_access import annotation_history as history_db
from app.services.database_access import contours as contours_db
from app.services.database_access import scene_graph as graph_db
from app.services.object_query import ObjectQuery, RelatedCondition, matching_rows
from tests.test_object_retrieval import _second_world_image
from tests.test_scene_graph import ANN, _add, db, world  # noqa: F401 (fixtures)


@pytest.fixture
def colony(db, world):
    """The same colony outlined on two images, plus an unrelated fragment."""
    other = _second_world_image(db, world, "survey2.png")
    from app.database.masks import Masks
    second = {**world, "image": other, "mask": db.query(Masks).filter_by(image_id=other.id).one()}
    a = _add(db, world, cx=200)
    b = _add(db, second, cx=220)
    c = _add(db, second, cx=600)
    lone = _add(db, world, cx=800)
    return {"a": a, "b": b, "c": c, "lone": lone, "second": second}


def _group(db, world, ids, name="same_colony"):
    group, created = graph_db.add_group(db, world["dataset"].id, ids, type_name=name, username=ANN)
    db.commit()
    return group, created


def test_a_group_links_objects_across_images(db, world, colony):
    group, created = _group(db, world, [colony["a"].id, colony["b"].id, colony["c"].id])
    assert group.is_group and sorted(group.member_ids) == sorted([colony["a"].id, colony["b"].id, colony["c"].id])
    assert created and created[0]["subject_id"] is None and len(created[0]["members"]) == 3
    again, created_again = _group(db, world, [colony["c"].id, colony["a"].id, colony["b"].id])
    assert again.id == group.id and created_again == []


def test_a_group_needs_two_objects_of_the_dataset(db, world, colony):
    with pytest.raises(InvalidSceneGraphError, match="at least two"):
        graph_db.add_group(db, world["dataset"].id, [colony["a"].id, colony["a"].id], type_name="x")


def test_the_export_gives_group_members_one_shared_id(db, world, colony):
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id])
    values, columns = graph_db.relationship_columns(db, world["dataset"].id,
                                                    [colony["a"].id, colony["b"].id, colony["lone"].id])
    assert "same_colony_group" in columns
    assert values[colony["a"].id]["same_colony_group"] == values[colony["b"].id]["same_colony_group"] == str(group.id)
    assert colony["lone"].id not in values


def test_a_query_finds_group_members_in_any_direction(db, world, colony):
    _group(db, world, [colony["a"].id, colony["b"].id])
    ids = lambda **kw: {r[0].id for r in matching_rows(db, world["dataset"].id,
                                                        ObjectQuery(related=[RelatedCondition(type="same_colony", **kw)]))}
    assert ids() == ids(direction="in") == {colony["a"].id, colony["b"].id}
    assert colony["lone"].id in ids(negate=True)


def test_removing_objects_from_a_group(db, world, colony):
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id, colony["c"].id])
    deleted, changed = graph_db.remove_from_relationships(db, world["dataset"].id, [colony["c"].id])
    db.commit()
    assert deleted == [] and len(changed) == 1
    assert sorted(db.get(ObjectRelationships, group.id).member_ids) == sorted([colony["a"].id, colony["b"].id])
    deleted, _ = graph_db.remove_from_relationships(db, world["dataset"].id, [colony["b"].id])
    db.commit()
    assert [d["id"] for d in deleted] == [group.id] and db.get(ObjectRelationships, group.id) is None


def test_deleting_a_member_keeps_a_big_group_and_drops_a_pair(db, world, colony):
    trio, _ = _group(db, world, [colony["a"].id, colony["b"].id, colony["c"].id])
    pair, _ = _group(db, world, [colony["a"].id, colony["lone"].id], name="touches_group")
    trio_id, pair_id, b_id, c_id = trio.id, pair.id, colony["b"].id, colony["c"].id
    asyncio.run(contours_db.delete_contour(colony["a"].id, db))
    db.expire_all()
    assert sorted(db.get(ObjectRelationships, trio_id).member_ids) == sorted([b_id, c_id])
    assert db.get(ObjectRelationships, pair_id) is None


def test_undo_puts_a_deleted_member_back_into_its_group(db, world, colony):
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id, colony["c"].id])
    a_id = colony["a"].id
    snapshot = history_db.snapshot_subtree(a_id, db)
    asyncio.run(contours_db.delete_contour(a_id, db))
    history_db.record_delete(db, world["mask"].id, ANN, snapshot)
    history_db.undo(world["mask"].id, ANN, db)
    db.expire_all()
    assert a_id in db.get(ObjectRelationships, group.id).member_ids


def test_merging_objects_moves_group_membership(db, world, colony):
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id])
    graph_db.transfer(db, world["dataset"].id, [colony["a"].id], colony["lone"].id, move_relationships=True)
    db.commit()
    assert sorted(db.get(ObjectRelationships, group.id).member_ids) == sorted([colony["b"].id, colony["lone"].id])


def test_the_image_graph_lists_groups_apart_from_edges(db, world, colony):
    _group(db, world, [colony["a"].id, colony["b"].id])
    graph_db.add_relationships(db, world["dataset"].id, colony["a"].id, [colony["lone"].id], type_name="touches")
    db.commit()
    graph = graph_db.image_scene_graph(db, world["image"].id)
    assert [e["type"] for e in graph["relationships"] if not e["builtin"]] == ["touches"]
    [group] = graph["groups"]
    assert group["kind"] == "group" and group["foreign_ends"] == [colony["b"].id]
    assert group["member_images"] == {str(colony["a"].id): world["image"].id,
                                      str(colony["b"].id): colony["second"]["image"].id}


def test_group_routes_with_undo(db, world, colony, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker
    from app.database import get_session
    from app.database.users import Users
    from app.routes.general.scene_graph import router
    from app.schemas.auth_user import AuthenticatedUser
    from app.services.auth import get_current_user

    db.query(Users).filter_by(username=ANN).one().global_role = "admin"
    db.commit()
    Session = sessionmaker(bind=db.get_bind())
    app = FastAPI()
    app.include_router(router)

    def session():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser.from_query(
        Session().query(Users).filter_by(username=ANN).one())
    client = TestClient(app)
    ds = world["dataset"].id
    ids = [colony["a"].id, colony["b"].id, colony["c"].id]

    made = client.post(f"/scene-graph/dataset/{ds}/groups", json={"contour_ids": ids, "type_name": "same_colony"})
    assert made.status_code == 200, made.text
    group_id = made.json()["group"]["id"]
    removed = client.post(f"/scene-graph/dataset/{ds}/relationships/remove",
                          json={"contour_ids": [colony["c"].id], "type_name": "same_colony"})
    assert removed.json()["changed"] == [group_id]
    db.expire_all()
    assert len(db.get(ObjectRelationships, group_id).members) == 2

    history_db.undo(world["mask"].id, ANN, db)     # the removal is filed under the group's first member
    db.expire_all()
    assert sorted(db.get(ObjectRelationships, group_id).member_ids) == sorted(ids)


def test_linking_from_an_object_grows_its_group(db, world, colony):
    first, _ = _group(db, world, [colony["a"].id, colony["b"].id], name="same_as")
    grown, changes = graph_db.add_group(db, world["dataset"].id, [colony["a"].id, colony["c"].id],
                                        type_name="same_as", extend=True)
    db.commit()
    assert grown.id == first.id and len(changes) == 2
    assert sorted(grown.member_ids) == sorted([colony["a"].id, colony["b"].id, colony["c"].id])
    # Without extend, the same request is a group of its own.
    pair, _ = graph_db.add_group(db, world["dataset"].id, [colony["a"].id, colony["lone"].id],
                                 type_name="same_as")
    assert pair.id != first.id


def test_a_group_change_across_images_is_one_undo_step(db, world, colony):
    """Taking out the first member moves the group's anchor to another image. Its old and
    new state stay one step on the first image, so no undo can delete the group."""
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id, colony["c"].id])
    deleted, changed = graph_db.remove_from_relationships(db, world["dataset"].id, [colony["a"].id])
    after = [graph_db.edge_state(db.get(ObjectRelationships, state["id"])) for state in changed]
    db.commit()
    history_db.record_relationship_changes(db, ANN, created=after, deleted=[*deleted, *changed])

    second_mask = colony["second"]["mask"].id
    assert history_db.get_status(second_mask, ANN, db)["can_undo"] is False
    history_db.undo(world["mask"].id, ANN, db)
    db.expire_all()
    assert sorted(db.get(ObjectRelationships, group.id).member_ids) == \
        sorted([colony["a"].id, colony["b"].id, colony["c"].id])


def test_growing_someone_elses_group_needs_the_right_to_edit_it(db, world, colony):
    group, _ = _group(db, world, [colony["a"].id, colony["b"].id], name="same_as")
    with pytest.raises(PermissionError):
        graph_db.add_group(db, world["dataset"].id, [colony["a"].id, colony["c"].id], type_name="same_as",
                           username="someone_else", extend=True, may_change_others=False)
    db.rollback()
    assert sorted(db.get(ObjectRelationships, group.id).member_ids) == sorted([colony["a"].id, colony["b"].id])
    # Its author may grow it.
    grown, _ = graph_db.add_group(db, world["dataset"].id, [colony["a"].id, colony["c"].id], type_name="same_as",
                                  username=ANN, extend=True, may_change_others=False)
    assert grown.id == group.id and len(grown.member_ids) == 3
