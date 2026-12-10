"""Object retrieval: child-count and derived-metric conditions, the paged object query and
the object crops behind the data manager's object grid."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import config
from app.database.users import Users
from app.exceptions import InvalidSceneGraphError
from app.services import derived_metrics as dm
from app.services import object_crops
from app.services.database_access import derived_metrics as derived_db
from app.services.object_query import ChildCount, Condition, ObjectQuery, matching_rows, query_page
from tests.test_scene_graph import ANN, HEIGHT, WIDTH, _add, db, world  # noqa: F401 (fixtures)
from tests.test_scene_graph_routes import ctx  # noqa: F401 (fixture)


def _ids(db, world, **query):
    return [row[0].id for row in matching_rows(db, world["dataset"].id, ObjectQuery(**query))]


@pytest.fixture
def corals(db, world):
    """Three fragments with 0, 2 and 3 polyps; one rock with a polyp-labelled child."""
    bare = _add(db, world, cx=100, cy=100, half=40)
    few = _add(db, world, cx=300, cy=300, half=60)
    many = _add(db, world, cx=600, cy=600, half=80)
    for parent, count in ((few, 2), (many, 3)):
        for i in range(count):
            _add(db, world, cx=parent_x(parent) - 30 + 20 * i, cy=parent_y(parent), half=5,
                 label="polyp", parent_id=parent.id)
    rock = _add(db, world, cx=850, cy=150, half=40, label="substrate")
    return {"bare": bare, "few": few, "many": many, "rock": rock}


def parent_x(contour):
    return round(sum(contour.x) / len(contour.x) * WIDTH)


def parent_y(contour):
    return round(sum(contour.y) / len(contour.y) * HEIGHT)


# --------------------------------------------------------------------------- #
# Child counts
# --------------------------------------------------------------------------- #
def test_a_child_count_finds_fragments_with_enough_polyps(db, world, corals):
    polyps = ChildCount(label_ids=[world["polyp"].id])
    assert _ids(db, world, where=[Condition(child_count=polyps, op="gte", value=2)]) == \
        [corals["few"].id, corals["many"].id]
    assert _ids(db, world, where=[Condition(child_count=polyps, op="gt", value=2)]) == [corals["many"].id]
    # Zero is a count like any other: every object without polyps.
    assert set(_ids(db, world, where=[Condition(child_count=polyps, op="eq", value=0)])) >= \
        {corals["bare"].id, corals["rock"].id}


def test_a_child_count_of_another_label_counts_nothing_here(db, world, corals):
    substrate = ChildCount(label_ids=[world["substrate"].id])
    assert _ids(db, world, where=[Condition(child_count=substrate, op="gte", value=1)]) == []
    # No label = children of any label.
    assert _ids(db, world, where=[Condition(child_count=ChildCount(), op="gte", value=3)]) == [corals["many"].id]


def test_a_child_count_only_counts_reviewed_children_when_unreviewed_are_excluded(db, world, corals):
    reviewer = db.query(Users).filter_by(username=ANN).one()
    for contour in (corals["few"], corals["many"]):
        contour.reviewed_by.append(reviewer)
    from app.database.contours import Contours
    first_polyp = db.query(Contours).filter_by(parent_id=corals["many"].id).order_by(Contours.id).first()
    first_polyp.reviewed_by.append(reviewer)
    db.commit()
    query = dict(where=[Condition(child_count=ChildCount(label_ids=[world["polyp"].id]), op="gte", value=1)],
                 exclude_unreviewed=True)
    assert _ids(db, world, **query) == [corals["many"].id]


def test_child_count_conditions_are_checked(db, world):
    with pytest.raises(ValidationError, match="child count takes"):
        Condition(child_count=ChildCount(), op="in", values=[1])
    with pytest.raises(ValidationError, match="exactly one"):
        Condition(child_count=ChildCount(), metric="area", op="gt", value=1)
    with pytest.raises(InvalidSceneGraphError, match="no label with id 9999"):
        _ids(db, world, where=[Condition(child_count=ChildCount(label_ids=[9999]), op="gt", value=1)])
    with pytest.raises(InvalidSceneGraphError, match="needs a number"):
        _ids(db, world, where=[Condition(child_count=ChildCount(), op="gt", value=None)])


# --------------------------------------------------------------------------- #
# Derived metrics
# --------------------------------------------------------------------------- #
def _density(world):
    return dm.DerivedMetricDefinition(
        key="polyp_density", name="Polyp density", label_ids=[world["fragment"].id],
        expression={"type": "binary", "op": "/",
                    "left": {"type": "rollup", "scope": "children", "agg": "count",
                             "label_ids": [world["polyp"].id]},
                    "right": {"type": "metric", "metric": "area"}},
    )


def test_a_derived_metric_filters_objects(db, world, corals):
    derived_db.create(db, world["dataset"].id, _density(world), ANN)
    db.commit()
    # few: 2 polyps / 120² px; many: 3 / 160² px; bare: 0.
    few_density = 2 / 120 ** 2
    many_density = 3 / 160 ** 2
    threshold = (few_density + many_density) / 2
    assert _ids(db, world, where=[Condition(derived="polyp_density", op="gt", value=threshold)]) == [corals["few"].id]
    assert _ids(db, world, where=[Condition(derived="polyp_density", op="gt", value=0)]) == \
        [corals["few"].id, corals["many"].id]
    # The formula is for fragments: the rock has no value at all.
    unset = _ids(db, world, where=[Condition(derived="polyp_density", op="not_set")])
    assert corals["rock"].id in unset and corals["bare"].id not in unset


def test_an_unknown_derived_metric_is_refused(db, world, corals):
    with pytest.raises(InvalidSceneGraphError, match="no derived metric 'cvi'"):
        _ids(db, world, where=[Condition(derived="cvi", op="gt", value=0)])
    with pytest.raises(ValidationError, match="metric condition"):
        Condition(derived="polyp_density", op="in", values=[1])


# --------------------------------------------------------------------------- #
# The paged query
# --------------------------------------------------------------------------- #
def test_a_page_counts_everything_and_returns_a_slice(db, world, corals):
    query = ObjectQuery(label_ids=[world["polyp"].id], metrics=["area"])
    first = query_page(db, world["dataset"].id, query, limit=2, offset=0)
    second = query_page(db, world["dataset"].id, query, limit=2, offset=2)

    assert first["total"] == second["total"] == 5
    assert len(first["items"]) == 2 and len(second["items"]) == 2
    assert not {i["id"] for i in first["items"]} & {i["id"] for i in second["items"]}
    # Label counts ignore the query's own label filter, so every chip has its number.
    assert first["label_counts"] == {str(world["fragment"].id): 3, str(world["polyp"].id): 5,
                                     str(world["substrate"].id): 1}
    item = first["items"][0]
    assert item["label"] == world["polyp"].name and item["image_id"] == world["image"].id
    assert item["values"]["area"] == pytest.approx(100, rel=0.05)
    assert first["units"]["area"] == "px²"


def test_a_page_item_has_its_box_in_image_pixels(db, world, corals):
    page = query_page(db, world["dataset"].id, ObjectQuery(label_ids=[world["substrate"].id]), 10, 0)
    assert page["items"][0]["bbox"] == pytest.approx([810, 110, 890, 190])
    assert page["items"][0]["image_size"] == [WIDTH, HEIGHT]


def test_the_crop_version_changes_when_a_child_is_added(db, world, corals):
    def version():
        page = query_page(db, world["dataset"].id, ObjectQuery(label_ids=[world["fragment"].id]), 10, 0)
        return {i["id"]: i["crop_version"] for i in page["items"]}

    before = version()
    _add(db, world, cx=100, cy=100, half=5, label="polyp", parent_id=corals["bare"].id)
    after = version()
    assert before[corals["bare"].id] != after[corals["bare"].id]
    assert before[corals["few"].id] == after[corals["few"].id]


def test_a_page_with_a_derived_condition(db, world, corals):
    derived_db.create(db, world["dataset"].id, _density(world), ANN)
    db.commit()
    page = query_page(db, world["dataset"].id,
                      ObjectQuery(where=[Condition(derived="polyp_density", op="gt", value=0)]), 10, 0)
    assert page["total"] == 2
    assert page["label_counts"] == {str(world["fragment"].id): 2}
    assert page["units"]["polyp_density"] == "/px²"
    assert all("polyp_density" in item["values"] for item in page["items"])


# --------------------------------------------------------------------------- #
# Crops
# --------------------------------------------------------------------------- #
GREEN, RED = (20, 160, 60), (200, 30, 30)


@pytest.fixture
def pictured(db, world, tmp_path, monkeypatch):
    """The world's image on disk (green), with a half-size thumbnail (red) so a test
    can tell which one a crop was cut from."""
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    object_crops._decoded.clear()
    full, thumb = tmp_path / "reef.png", tmp_path / "reef_thumb.png"
    Image.new("RGB", (WIDTH, HEIGHT), GREEN).save(full)
    Image.new("RGB", (WIDTH // 2, HEIGHT // 2), RED).save(thumb)
    world["image"].file_path, world["image"].thumbnail_file_path = str(full), str(thumb)
    db.commit()
    return world


def _pixels(path):
    with Image.open(path) as picture:
        return picture.convert("RGB"), picture.format


def test_a_crop_is_cut_from_the_full_image_and_outlined(db, pictured):
    fragment = _add(db, pictured, cx=200, cy=200, half=20)
    job = object_crops.plan_crop(db, fragment.id, size=128)
    picture, fmt = _pixels(object_crops.render(job))

    assert fmt == "WEBP" and picture.size == (128, 128)
    centre = picture.getpixel((64, 64))
    assert abs(centre[1] - GREEN[1]) < 25 and centre[0] < 80      # the full image, not the thumbnail
    blue = object_crops._rgb(object_crops.label_colour(fragment.label_id))
    # The outline crosses the middle row at the object's edges: 40 px of 52 across.
    row = [picture.getpixel((x, 64)) for x in range(128)]
    assert any(sum(abs(a - b) for a, b in zip(px, blue)) < 90 for px in row)


def test_a_large_object_is_cut_from_the_thumbnail(db, pictured, monkeypatch):
    big = _add(db, pictured, cx=500, cy=500, half=380)
    monkeypatch.setattr(object_crops, "_open_full", lambda path, reduce=1: pytest.fail("decoded the full image"))
    picture, _ = _pixels(object_crops.render(object_crops.plan_crop(db, big.id, size=128)))
    assert picture.getpixel((64, 64))[0] > 150     # red: the thumbnail


def test_an_object_at_the_edge_is_padded_not_shifted(db, pictured):
    corner = _add(db, pictured, cx=10, cy=10, half=10)
    picture, _ = _pixels(object_crops.render(object_crops.plan_crop(db, corner.id, size=64)))
    top_left = picture.getpixel((1, 1))
    assert sum(abs(a - b) for a, b in zip(top_left, object_crops._BACKGROUND)) < 30


def test_crops_are_cached_and_replaced_when_the_outline_changes(db, pictured):
    fragment = _add(db, pictured, cx=300, cy=300, half=30)
    first = object_crops.render(object_crops.plan_crop(db, fragment.id))
    assert object_crops.render(object_crops.plan_crop(db, fragment.id)) == first

    fragment.x = [x + 0.01 for x in fragment.x]
    db.commit()
    second = object_crops.render(object_crops.plan_crop(db, fragment.id))
    assert second != first and second.is_file() and not first.exists()


def test_children_change_the_crop_and_can_be_left_out(db, pictured):
    fragment = _add(db, pictured, cx=300, cy=300, half=60)
    alone = object_crops.plan_crop(db, fragment.id).key
    _add(db, pictured, cx=300, cy=300, half=10, label="polyp", parent_id=fragment.id)
    assert object_crops.plan_crop(db, fragment.id).key != alone
    assert object_crops.plan_crop(db, fragment.id, children=False).key == alone
    assert object_crops.plan_crop(db, fragment.id, colour="#000000").key != alone


def test_a_missing_image_file_is_a_crop_error(db, world, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    world["image"].file_path = str(tmp_path / "gone.png")
    world["image"].thumbnail_file_path = str(tmp_path / "gone_thumb.png")
    db.commit()
    fragment = _add(db, world, cx=200, cy=200, half=20)
    with pytest.raises(object_crops.ObjectCropError, match="missing"):
        object_crops.render(object_crops.plan_crop(db, fragment.id))


def test_colours_are_checked():
    assert object_crops.normalise_colour("3B82F6") == "#3b82f6"
    assert object_crops.normalise_colour(None) is None
    with pytest.raises(ValueError):
        object_crops.normalise_colour("blue")
    # The frontend's rule: palette entry at id - 1, wrapping.
    assert object_crops.label_colour(1) == object_crops.label_colour(13) == "#3b82f6"


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@pytest.fixture
def http(ctx, tmp_path, monkeypatch):  # noqa: F811
    from app.database import get_session
    from app.routes.general.contours import router as contours_router
    from app.routes.general.scene_graph import router as scene_graph_router
    from app.schemas.auth_user import AuthenticatedUser
    from app.services.auth import get_current_user

    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    object_crops._decoded.clear()
    Image.new("RGB", (100, 80), GREEN).save(tmp_path / "a.png")
    Session = ctx["Session"]
    app = FastAPI()
    app.include_router(scene_graph_router)
    app.include_router(contours_router)
    current = {"username": "curator"}

    def _session():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def _user():
        session = Session()
        try:
            return AuthenticatedUser.from_query(session.query(Users).filter_by(username=current["username"]).one())
        finally:
            session.close()

    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_current_user] = _user
    client = TestClient(app)

    def as_user(username):
        current["username"] = username
        return client

    return as_user


def test_the_page_route(http, ctx):  # noqa: F811
    response = http("ann").post(f"/scene-graph/dataset/{ctx['dataset_id']}/objects/page",
                                json={"query": {"label_ids": [ctx["label_id"]]}, "limit": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 2 and len(body["items"]) == 1 and body["items"][0]["crop_version"]

    bad = http("ann").post(f"/scene-graph/dataset/{ctx['dataset_id']}/objects/page",
                           json={"query": {"where": [{"attribute": "colour", "value": "red"}]}})
    assert bad.status_code == 422


def test_the_crop_route(http, ctx):  # noqa: F811
    url = f"/contours/{ctx['ann_contour']}/crop?size=64&v=abc"
    response = http("ann").get(url)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/webp"
    assert "max-age=86400" in response.headers["cache-control"]
    assert http("ann").get(f"/contours/{ctx['ann_contour']}/crop?color=blue").status_code == 422
    assert http("ann").get("/contours/99999/crop").status_code == 404


def test_the_crop_route_needs_read_access(http, ctx):  # noqa: F811
    db = ctx["Session"]()
    db.add(Users(username="stranger", hashed_password="x"))
    db.commit()
    db.close()
    assert http("stranger").get(f"/contours/{ctx['ann_contour']}/crop").status_code == 403


def test_crops_stream_one_line_per_object(http, ctx):  # noqa: F811
    import json
    ids = [ctx["ann_contour"], ctx["curator_contour"], 99999]
    response = http("ann").post(f"/scene-graph/dataset/{ctx['dataset_id']}/objects/crops",
                                json={"ids": ids, "size": 64,
                                      "colors": {str(ctx["ann_contour"]): "#000000"}})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines()]
    by_id = {line["id"]: line for line in lines}
    assert set(by_id) == set(ids)
    assert by_id[99999]["error"]
    assert by_id[ctx["ann_contour"]]["src"].startswith("data:image/webp;base64,")


def test_crops_of_another_dataset_are_not_streamed(http, ctx):  # noqa: F811
    response = http("ann").post("/scene-graph/dataset/99/objects/crops", json={"ids": [ctx["ann_contour"]]})
    assert response.status_code in (403, 404)


def test_render_many_reports_failures_without_stopping(db, pictured):
    good = _add(db, pictured, cx=200, cy=200, half=20)
    broken = object_crops.plan_crop(db, good.id)
    broken.image_path = "/nowhere.png"
    broken.thumbnail_path = None
    broken.contour_id = -1
    results = {job.contour_id: result for job, result in
               object_crops.render_many([object_crops.plan_crop(db, good.id), broken])}
    assert results[good.id].is_file()
    assert isinstance(results[-1], object_crops.ObjectCropError)


# --------------------------------------------------------------------------- #
# Image status and image matching (the data manager with no label chosen)
# --------------------------------------------------------------------------- #
def _second_world_image(db, world, name="empty.png"):
    from app.database.images import Images
    from app.database.masks import Masks
    image = Images(dataset_id=world["dataset"].id, file_name=name, file_path=f"/tmp/{name}",
                   thumbnail_file_path="/tmp/t2.png", width=WIDTH, height=HEIGHT, color_mode="RGB",
                   scale_x=1.0, scale_y=1.0, unit="px")
    db.add(image)
    db.flush()
    db.add(Masks(image_id=image.id, fully_annotated=False, file_path=f"/tmp/m_{name}"))
    db.commit()
    return image


def test_an_image_status_condition_follows_the_workflow(db, world, corals):
    annotated = Condition(image_status="annotate", op="eq", value="finished")
    assert _ids(db, world, where=[annotated]) == []
    world["mask"].fully_annotated = True
    db.commit()
    assert len(_ids(db, world, where=[annotated])) == 9      # every object on that image
    started = Condition(image_status="annotate", op="in", values=["in_progress", "not_started"])
    assert _ids(db, world, where=[started]) == []


def test_image_status_values_are_checked(db, world, corals):
    with pytest.raises(ValidationError, match="image status takes"):
        Condition(image_status="review", op="gt", value="finished")
    with pytest.raises(InvalidSceneGraphError, match="'done' is not one of"):
        _ids(db, world, where=[Condition(image_status="annotate", op="eq", value="done")])
    with pytest.raises(InvalidSceneGraphError, match="'blocked' is not one of"):
        _ids(db, world, where=[Condition(image_status="calibrate", op="eq", value="blocked")])


def test_images_match_by_image_conditions_even_without_objects(db, world, corals):
    from app.services.object_query import match_images
    empty = _second_world_image(db, world)
    everything = match_images(db, world["dataset"].id, ObjectQuery())
    assert everything["image_ids"] == [world["image"].id, empty.id]
    not_started = match_images(db, world["dataset"].id, ObjectQuery(
        where=[Condition(image_status="annotate", op="eq", value="not_started")]))
    assert not_started["image_ids"] == [empty.id]


def test_images_match_by_the_objects_they_hold(db, world, corals):
    from app.services.object_query import match_images
    empty = _second_world_image(db, world)
    polyps = Condition(child_count=ChildCount(label_ids=[world["polyp"].id]), op="gte", value=3)
    result = match_images(db, world["dataset"].id, ObjectQuery(where=[polyps]))
    assert result["image_ids"] == [world["image"].id] and empty.id not in result["image_ids"]
    assert result["label_counts"] == {str(world["fragment"].id): 1}


def test_the_image_match_route(http, ctx):  # noqa: F811
    response = http("ann").post(f"/scene-graph/dataset/{ctx['dataset_id']}/images/match",
                                json={"where": [{"image_status": "annotate", "op": "eq", "value": "in_progress"}]})
    assert response.status_code == 200, response.text
    assert response.json()["image_ids"] == [ctx["image_id"]]


# --------------------------------------------------------------------------- #
# Sorting the grid with the review queue's methods
# --------------------------------------------------------------------------- #
def _order(db, world, **sort):
    from app.services.object_sort import ObjectSort
    page = query_page(db, world["dataset"].id, ObjectQuery(label_ids=[world["fragment"].id]), 10, 0,
                      ObjectSort(**sort))
    return [item["id"] for item in page["items"]]


def test_fragments_sort_by_a_measurement(db, world, corals):
    biggest_first = _order(db, world, method="measurement", metric="area", direction="descending")
    assert biggest_first == [corals["many"].id, corals["few"].id, corals["bare"].id]
    assert _order(db, world, method="measurement", metric="area", direction="ascending") == biggest_first[::-1]


def test_fragments_sort_by_a_derived_measurement(db, world, corals):
    derived_db.create(db, world["dataset"].id, _density(world), ANN)
    db.commit()
    assert _order(db, world, method="measurement", metric="polyp_density", direction="descending")[:2] == \
        [corals["few"].id, corals["many"].id]


def test_the_review_queue_methods_sort_the_grid(db, world, corals):
    corals["few"].confidence_score = 0.3
    corals["many"].confidence_score = 0.6
    db.commit()
    assert _order(db, world, method="confidence", direction="ascending") == \
        [corals["few"].id, corals["many"].id, corals["bare"].id]


def test_an_unknown_sort_is_refused(db, world, corals):
    with pytest.raises(InvalidSceneGraphError, match="Unknown sorting method"):
        _order(db, world, method="vibes")
    with pytest.raises(InvalidSceneGraphError, match="needs a metric"):
        _order(db, world, method="measurement")


def test_sort_options_list_the_review_methods(http, ctx):  # noqa: F811
    keys = [o["key"] for o in http("ann").get(f"/scene-graph/dataset/{ctx['dataset_id']}/objects/sort-options").json()["options"]]
    assert keys[:2] == ["as_listed", "measurement"] and {"hierarchy", "confidence", "uncertainty"} <= set(keys)


def test_a_page_can_carry_the_index_of_every_match(db, world, corals):
    page = query_page(db, world["dataset"].id, ObjectQuery(label_ids=[world["polyp"].id]), 2, 0,
                      include_index=True)
    assert len(page["items"]) == 2 and len(page["index"]) == 5
    assert [e["id"] for e in page["index"][:2]] == [i["id"] for i in page["items"]]
    assert page["index"][0]["mask_id"] == world["mask"].id == page["items"][0]["mask_id"]
