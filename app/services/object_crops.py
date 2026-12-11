"""Small pictures of single objects, for the data manager's object grid.

A crop is a square around the object's bounding box with some margin, the object's
outline drawn in its label colour and, thinner, the outlines of its children (the polyps
of a coral fragment). Rendered here rather than in the browser so that a polyp a few
pixels wide in the 500 px thumbnail is still cut from the full-resolution image.

Speed comes from three places:

* **Disk cache.** A rendered crop is a file keyed by everything it draws (the points,
  labels, size, margin and colour), so an edited outline is simply a new key. Stale
  files of the same object are removed when a new one is written.
* **Thumbnail first.** When the image's thumbnail has enough pixels for the requested
  size, the crop is cut from it: decoding a 500 px PNG costs far less than a 20 MP JPEG.
* **Decoded-image cache.** A grid page is ordered by image, so many crops in a row come
  from one image. The last few decoded full-resolution images are kept in memory, and a
  per-file lock stops parallel requests from decoding the same file at once.

Label colours follow the frontend's rule (the palette entry at ``label id - 1``), so a
crop matches the canvas. A client that resolved another colour for the object (a local
override) passes it in.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy.orm import Session

import config
from app.database.contours import Contours
from app.database.images import Images
from app.database.masks import Masks

logger = getLogger(__name__)

#: Bump when the drawing changes, so cached crops are rendered again.
CROP_STYLE_VERSION = 2

#: Mirrors ``CLASS_PALETTE`` in the frontend's ``src/styles/theme.js``.
LABEL_PALETTE = [
    "#3b82f6", "#f97316", "#22c55e", "#8b5cf6", "#ef4444", "#06b6d4",
    "#f59e0b", "#ec4899", "#84cc16", "#6366f1", "#14b8a6", "#f43f5e",
]

#: Outside the image (an object at its edge) the crop shows this, not black.
_BACKGROUND = (38, 42, 48)

#: A crop never zooms in further than this many image pixels across, so a speck of a
#: few pixels still shows some surroundings.
MIN_SIDE_PX = 48

#: Drawn at this multiple of the output size and scaled down, which smooths the lines.
_SUPERSAMPLE = 2

_DECODED_CACHE_SIZE = 4


class ObjectCropError(Exception):
    """The crop cannot be made (no such object, image file missing or unreadable)."""


def label_colour(label_id: int | None) -> str:
    """The frontend's default colour for a label (``getLabelColor`` in ``labelColors.js``)."""
    base = label_id if isinstance(label_id, int) else 1
    return LABEL_PALETTE[(base - 1) % len(LABEL_PALETTE)]


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def normalise_colour(colour: str | None) -> str | None:
    """``"#3b82f6"`` / ``"3B82F6"`` -> ``"#3b82f6"``; None stays None.

    :raises ValueError: for anything that is not six hex digits.
    """
    if colour is None or colour == "":
        return None
    value = colour.strip().lstrip("#").lower()
    if len(value) != 6 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"'{colour}' is not a colour like #3b82f6.")
    return f"#{value}"


@dataclass
class CropJob:
    """Everything needed to render one crop, read from the database up front so the
    image work can run off the request thread without a session."""
    contour_id: int
    dataset_id: int
    image_id: int
    image_path: str
    thumbnail_path: str | None
    width: int
    height: int
    outline: tuple[list[float], list[float]]
    colour: str
    children: list[tuple[list[float], list[float], str]]
    size: int
    pad: float
    key: str

    @property
    def cache_path(self) -> Path:
        return crop_dir(self.dataset_id) / f"{self.contour_id}-{self.size}-{self.key}.webp"


def crop_dir(dataset_id: int) -> Path:
    return Path(config.DATA_DIR) / "object_crops" / str(dataset_id)


def plan_crop(db: Session, contour_id: int, size: int = 256, pad: float = 0.15,
              colour: str | None = None, children: bool = True) -> CropJob:
    """Read what the crop of ``contour_id`` draws and work out its cache key."""
    jobs = plan_crops(db, [contour_id], size=size, pad=pad,
                      colours={contour_id: colour} if colour else None, children=children)
    if contour_id not in jobs:
        raise ObjectCropError(f"Object {contour_id} does not exist.")
    return jobs[contour_id]


def plan_crops(db: Session, contour_ids: list[int], size: int = 256, pad: float = 0.15,
               colours: dict[int, str] | None = None, children: bool = True,
               dataset_id: int | None = None) -> dict[int, CropJob]:
    """:func:`plan_crop` for many objects in two queries. Ids that do not exist (or,
    with ``dataset_id``, belong to another dataset) are left out."""
    if not contour_ids:
        return {}
    sql = (
        db.query(Contours.id, Contours.x, Contours.y, Contours.label_id, Images)
        .join(Masks, Masks.id == Contours.mask_id)
        .join(Images, Images.id == Masks.image_id)
        .filter(Contours.id.in_(contour_ids))
    )
    if dataset_id is not None:
        sql = sql.filter(Images.dataset_id == dataset_id)
    rows = sql.all()
    kids: dict[int, list] = {}
    if children and rows:
        for parent_id, x, y, label_id in (
            db.query(Contours.parent_id, Contours.x, Contours.y, Contours.label_id)
            .filter(Contours.parent_id.in_([row.id for row in rows]),
                    Contours.temporary == False)  # noqa: E712
            .order_by(Contours.id)
        ):
            kids.setdefault(parent_id, []).append((list(x or []), list(y or []), label_colour(label_id)))
    stamps: dict[str, int | None] = {}
    jobs = {}
    for contour_id, x, y, label_id, image in rows:
        if image.file_path not in stamps:
            try:
                stamps[image.file_path] = os.stat(image.file_path).st_mtime_ns
            except OSError:
                stamps[image.file_path] = None
        colour = (colours or {}).get(contour_id) or label_colour(label_id)
        outline = (list(x or []), list(y or []))
        own_kids = kids.get(contour_id, [])
        key = hashlib.sha1(json.dumps(
            [CROP_STYLE_VERSION, outline, colour, own_kids, size, pad, image.file_path,
             stamps[image.file_path], image.width, image.height],
            separators=(",", ":"),
        ).encode()).hexdigest()[:16]
        jobs[contour_id] = CropJob(
            contour_id=contour_id, dataset_id=image.dataset_id, image_id=image.id,
            image_path=image.file_path, thumbnail_path=image.thumbnail_file_path,
            width=int(image.width or 0), height=int(image.height or 0),
            outline=outline, colour=colour, children=own_kids, size=size, pad=pad, key=key,
        )
    return jobs


def render_many(jobs: list[CropJob], workers: int = 6):
    """Render ``jobs`` in parallel, yielding ``(job, path or ObjectCropError)`` in the order
    they finish, so a caller can stream each crop as soon as it exists.

    Submitted in image order, so the workers share decoded images instead of each
    decoding a different one.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def attempt(job):
        try:
            return render(job)
        except ObjectCropError as exc:
            return exc

    ordered = sorted(jobs, key=lambda job: (job.image_id, job.contour_id))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(attempt, job): job for job in ordered}
        for future in as_completed(futures):
            yield futures[future], future.result()


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
_decoded: OrderedDict[tuple[str, int, int], Image.Image] = OrderedDict()
_decoded_lock = threading.Lock()
_file_locks: dict[str, threading.Lock] = {}


def _display_path(path: str, thumbnail_path: str | None) -> str:
    """The file to decode: for a TIFF its cached 8-bit PNG preview, else the file itself."""
    from app.services.database_access import images as images_db
    preview = images_db.tiff_preview_file(path, thumbnail_path)
    return str(preview) if preview is not None else path


def _open_full(path: str, reduce: int = 1) -> Image.Image:
    """The decoded RGB image at ``path``, from the small in-memory cache when possible.

    ``reduce`` (1, 2, 4 or 8) lets a JPEG decode at that fraction of its size, which
    costs a fraction of the time: a large object needs no more pixels than the crop
    has. A cached decode at the same or a finer scale is used instead when there is one.
    Other formats always decode in full.
    """
    stamp = os.stat(path).st_mtime_ns
    with _decoded_lock:
        for (cached_path, cached_stamp, cached_reduce), decoded in reversed(_decoded.items()):
            if cached_path == path and cached_stamp == stamp and cached_reduce <= reduce:
                _decoded.move_to_end((cached_path, cached_stamp, cached_reduce))
                return decoded
        file_lock = _file_locks.setdefault(path, threading.Lock())
    with file_lock:
        with _decoded_lock:
            for (cached_path, cached_stamp, cached_reduce), decoded in _decoded.items():
                if cached_path == path and cached_stamp == stamp and cached_reduce <= reduce:
                    return decoded
        with Image.open(path) as handle:
            if handle.format != "JPEG":
                reduce = 1
            elif reduce > 1:
                handle.draft("RGB", (handle.size[0] // reduce, handle.size[1] // reduce))
            decoded = handle.convert("RGB")
        with _decoded_lock:
            _decoded[(path, stamp, reduce)] = decoded
            while len(_decoded) > _DECODED_CACHE_SIZE:
                _decoded.popitem(last=False)
        return decoded


def _square_box(job: CropJob) -> tuple[float, float, float]:
    """``(left, top, side)`` of the crop in full-resolution image pixels."""
    xs = [x * job.width for x in job.outline[0]] or [0.0]
    ys = [y * job.height for y in job.outline[1]] or [0.0]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * job.pad)
    side = max(side, MIN_SIDE_PX)
    return (x0 + x1) / 2 - side / 2, (y0 + y1) / 2 - side / 2, side


def _source(job: CropJob, side: float) -> tuple[Image.Image, float]:
    """The image to cut from and its scale relative to the full resolution.

    The thumbnail when it has at least the output's pixels across the crop, else the
    full image.
    """
    thumb = job.thumbnail_path
    if thumb and os.path.isfile(thumb) and job.width:
        try:
            with Image.open(thumb) as handle:
                thumb_width = handle.size[0]
                scale = thumb_width / job.width
                if side * scale >= job.size and handle.mode not in ("I;16", "I;16B", "I", "F"):
                    return handle.convert("RGB"), scale
        except OSError as exc:
            logger.debug("Thumbnail %s unusable for a crop: %s", thumb, exc)
    from app.services.database_access.images import TIFFPreviewError
    try:
        path = _display_path(job.image_path, job.thumbnail_path)
    except (TIFFPreviewError, OSError) as exc:
        raise ObjectCropError(f"The image of object {job.contour_id} cannot be read.") from exc
    if not os.path.isfile(path):
        raise ObjectCropError(f"The image file of object {job.contour_id} is missing.")
    # The coarsest JPEG decode that still has the output's pixels across the crop.
    reduce = next(r for r in (8, 4, 2, 1) if r == 1 or side / r >= job.size)
    try:
        full = _open_full(path, reduce)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ObjectCropError(f"The image of object {job.contour_id} cannot be read.") from exc
    return full, (full.size[0] / job.width if job.width else 1.0)


def _cut(source: Image.Image, left: float, top: float, side: float, out: int) -> Image.Image:
    """The square ``(left, top, side)`` of ``source`` scaled to ``out`` px, padded where it
    leaves the image."""
    box = (round(left), round(top), round(left + side), round(top + side))
    width = max(1, box[2] - box[0])
    canvas = Image.new("RGB", (width, width), _BACKGROUND)
    inner = (max(box[0], 0), max(box[1], 0), min(box[2], source.size[0]), min(box[3], source.size[1]))
    if inner[2] > inner[0] and inner[3] > inner[1]:
        canvas.paste(source.crop(inner), (inner[0] - box[0], inner[1] - box[1]))
    resample = Image.Resampling.LANCZOS if width > out else Image.Resampling.BICUBIC
    return canvas.resize((out, out), resample, reducing_gap=3.0)


def _draw_outline(draw: ImageDraw.ImageDraw, xs, ys, job: CropJob, left, top, side, out, colour, width,
                  round_joints=True):
    if len(xs) < 2:
        return
    factor = out / side
    points = [((x * job.width - left) * factor, (y * job.height - top) * factor) for x, y in zip(xs, ys)]
    draw.line(points + [points[0]], fill=_rgb(colour), width=width,
              joint="curve" if round_joints else None)


def render(job: CropJob) -> Path:
    """The crop as a WebP file, rendered now or taken from the disk cache."""
    target = job.cache_path
    if target.is_file():
        return target
    left, top, side = _square_box(job)
    source, scale = _source(job, side)
    big = job.size * _SUPERSAMPLE
    picture = _cut(source, left * scale, top * scale, side * scale, big)

    draw = ImageDraw.Draw(picture)
    for xs, ys, colour in job.children:
        _draw_outline(draw, xs, ys, job, left, top, side, big, colour, width=max(1, _SUPERSAMPLE),
                      round_joints=False)
    _draw_outline(draw, *job.outline, job, left, top, side, big, job.colour,
                  width=max(2, round(2.5 * _SUPERSAMPLE)))
    picture = picture.resize((job.size, job.size), Image.Resampling.LANCZOS)

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            # method 1: a fifth of the default's encoding time, a few percent larger.
            picture.save(handle, format="WEBP", quality=82, method=1)
        os.replace(temporary, target)
    except PermissionError:
        # Windows refuses to replace a file another request is reading: the same key
        # means the same picture, so the one already there will do.
        Path(temporary).unlink(missing_ok=True)
        if not target.is_file():
            raise
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    for old in target.parent.glob(f"{job.contour_id}-{job.size}-*.webp"):
        if old != target:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
    return target
