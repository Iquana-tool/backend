import logging
import os
from contextlib import asynccontextmanager
from logging import getLogger

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.database import get_context_session, init_db
from app.routes.general.admin import router as admin_router
from app.routes.general.usage_stats import router as usage_stats_router
from app.routes.general.annotation_history import router as annotation_history_router
from app.routes.general.annotation_queue import router as annotation_queue_router
from app.routes.general.auth import router as auth_router
from app.routes.general.calibration import router as calibration_router
from app.routes.general.contours import router as contour_router
from app.routes.general.datasets import router as dataset_router
from app.routes.general.image_metadata import router as image_metadata_router
from app.routes.general.images import router as image_router
from app.routes.general.stacks import router as stack_router
from app.routes.general.instance import router as instance_router
from app.routes.general.labels import router as label_router
from app.routes.general.scene_graph import router as scene_graph_router
from app.routes.general.object_batch import router as object_batch_router
from app.routes.general.masks import router as mask_router
from app.routes.general.members import invite_router, router as member_router
from app.routes.general.model_favorites import router as model_favorites_router
from app.routes.general.organizations import router as organizations_router
from app.routes.general.reviews import router as review_router
from app.routes.general.pixel_scale import router as scale_router
from app.routes.general.status import router as status_router
from app.routes.general.activity_log import router as activity_log_router
from app.routes.services.suggestion_router import router as suggestion_segmentation_router
from app.routes.services.annotation_plan_router import router as annotation_plan_router
from app.routes.general.setup_assistant import router as setup_assistant_router
from app.routes.services.label_space_router import router as label_space_router
from app.routes.services.prompted_router import router as prompted_segmentation_router
from app.routes.services.instance_seg_router import router as instance_segmentation_router
from app.routes.services.model_label_mapping_router import router as model_label_mapping_router
from app.routes.services.inference_router import router as batch_inference_router
from app.routes.services.cross_image_router import router as cross_image_router
from app.routes.websockets.image_annotation_session import router as image_annotation_session_router
from app.services.activity_log.config import get_config as get_activity_log_config
from app.services.activity_log.middleware import ActivityLogMiddleware
from app.services.activity_log.recorder import recorder as activity_recorder
from app.services.settings import encrypt_stored_secrets
from config import *

logger = getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Application startup/shutdown.

    Currently only the activity log: the recorder's queue is drained on the way out so a
    restart during a study does not lose the last few seconds of a participant's
    session. `stop()` is a no-op when the recorder never started.
    """
    yield
    activity_recorder.stop()


def create_app():
    logger.setLevel(logging.DEBUG)
    logger.debug("Creating FastAPI application")
    # Load environment variables
    load_dotenv()
    
    # Get allowed origins from environment variable
    allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    logger.debug(f"Allowed origins: {allowed_origins}")

    # Create all necessary directories
    os.makedirs(DATASETS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(THUMBNAILS_DIR, exist_ok=True)

    init_db()
    # Secrets saved before they were encrypted at rest; a no-op once none are left.
    encrypt_stored_secrets()

    root_path = os.getenv("FASTAPI_ROOT_PATH", "").strip()

    app = FastAPI(
        title="IQUANA API",
        description="FastAPI backend for IQUANA — Intelligent QUantification, ANnotation and Analysis",
        version="0.1.0",
        # Keep empty for local runs; set FASTAPI_ROOT_PATH behind reverse proxy.
        root_path=root_path,
        lifespan=_lifespan,
    )

    # Compress responses.
    #
    # The API's large payloads are all JSON, and JSON of this shape compresses roughly
    # tenfold: the per-contour quantification export measured 37 MB raw against 3.7 MB
    # gzipped, which is the difference between a page that takes a minute to fill and one
    # that takes a moment. Image payloads benefit for a different reason — images are
    # returned base64-encoded inside JSON, and gzip essentially recovers the third that
    # base64 adds.
    #
    # `compresslevel` is deliberately 6 rather than Starlette's default of 9. On that same
    # 37 MB export, level 9 spends 4.1s of server CPU to save 12% over level 6's 0.6s —
    # which would simply move the delay from the network to the server. 6 is the usual
    # gzip default and the right end of that curve.
    #
    # Starlette's own `exclude_content_types` default already skips what must not be
    # touched: already-compressed formats (the dataset ZIP export), images served as
    # binary, and `text/event-stream`, which would otherwise be buffered and break
    # streaming. Anything above `thread_minimum_size` is compressed in a worker thread, so
    # a large export does not block the event loop.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)

    # Configure CORS. Added after GZip so it ends up the outer middleware — Starlette
    # builds the stack in reverse order of registration — which keeps the CORS headers on
    # the response whether or not the body below it was compressed.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Activity log (user event capture). Everything here is conditional on the
    # deployment-level USER_EVENTS_ENABLED lock: when it is off the middleware is
    # never installed and the /activity-log routes do not exist, so the feature has
    # no runtime cost and no attack surface on a deployment that opted out.
    if get_activity_log_config().enabled:
        logger.info("Activity log enabled; installing capture middleware and routes.")
        # Resolve once here, with a session, so the stored runtime override is
        # read and cached at boot. Emit sites on the request path then hit the
        # cache instead of re-parsing the component list per event.
        with get_context_session() as activity_log_db:
            get_activity_log_config(activity_log_db)
        app.add_middleware(ActivityLogMiddleware)
        app.include_router(activity_log_router)

    # Root endpoint
    @app.get("/")
    async def root():
        return {"message": "This is the API for DFKI"}

    # Include the routers
    # General Routers
    app.include_router(status_router)
    app.include_router(instance_router)
    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(usage_stats_router)
    app.include_router(dataset_router)
    # Shares the /datasets prefix with the dataset router; the paths do not overlap.
    app.include_router(member_router)
    app.include_router(invite_router)
    app.include_router(organizations_router)
    app.include_router(review_router)
    app.include_router(annotation_queue_router)
    app.include_router(image_router)
    app.include_router(stack_router)
    app.include_router(image_metadata_router)
    app.include_router(image_annotation_session_router)
    app.include_router(mask_router)
    app.include_router(contour_router)
    app.include_router(annotation_history_router)
    app.include_router(label_router)
    app.include_router(scene_graph_router)
    app.include_router(object_batch_router)
    app.include_router(scale_router)
    # Generalises the /scale router above to every calibration kind; /scale stays
    # for the existing draw-a-line flow and its clients.
    app.include_router(calibration_router)
    app.include_router(model_favorites_router)

    # Services; Add your own service here!
    app.include_router(prompted_segmentation_router)
    app.include_router(suggestion_segmentation_router)
    app.include_router(instance_segmentation_router)
    app.include_router(model_label_mapping_router)
    app.include_router(label_space_router)
    app.include_router(annotation_plan_router)
    app.include_router(setup_assistant_router)
    app.include_router(cross_image_router)
    # Dataset-wide inference: orchestrates the services above over every image via Celery.
    app.include_router(batch_inference_router)

    return app
