"""FastAPI application factory, middleware, and router wiring."""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import root_router, v1_router
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, request_id_ctx, setup_logging
from app.services.ai_pipeline import _get_local_assistant, resolve_ai_root

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    setup_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        adapter_dir = resolve_ai_root() / "models" / "adapter"
        if (
            resolved_settings.app_env != "test"
            and os.getenv("PREWARM_AI", "1") == "1"
            and adapter_dir.exists()
        ):
            def _warm() -> None:
                try:
                    logger.info("Pre-warming local AI assistant and NLLB translator...")
                    assistant = _get_local_assistant()
                    assistant._ensure_nllb()
                    logger.info("AI models pre-warmed and ready.")
                except Exception as exc:
                    logger.warning("Failed to pre-warm AI assistant at startup: %s", exc)

            threading.Thread(target=_warm, daemon=True).start()
        yield

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Modular FastAPI backend for Track 03 / PS 03 — Regional Language AI "
            "for Essential Public Information. Provides validated API contracts, "
            "centralized error handling, configuration delivery, and clean "
            "integration interfaces for external AI/RAG/Speech modules."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: resolved_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=resolved_settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        token = request_id_ctx.set(req_id)
        start_time = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "%s %s -> %d (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(application)

    application.include_router(root_router)
    application.include_router(v1_router, prefix=resolved_settings.api_v1_prefix)

    return application


app = create_app()
