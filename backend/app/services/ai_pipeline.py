"""Integration interface and placeholder for the external AI/RAG pipeline.

This module intentionally contains NO AI, model serving, RAG, embeddings,
or speech processing logic. It defines the contract between the FastAPI API
layer and the AI team's module so integration can happen cleanly via either:
1. Implementing `AIPipelineService` in-process, or
2. Setting `AI_SERVICE_URL` in `.env` to forward requests over HTTP.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from fastapi import Depends
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.exceptions import (
    ServiceUnavailableError,
    UpstreamIntegrationError,
    UpstreamTimeoutError,
)
from app.core.logging import get_logger
from app.schemas.request import QueryRequest
from app.schemas.response import QueryResponse, SourceReference

logger = get_logger(__name__)

PLACEHOLDER_ANSWER = "Response will be provided by the integrated AI module"


@runtime_checkable
class AIPipelineService(Protocol):
    """Contract that any AI module adapter must satisfy."""

    async def generate_answer(self, request: QueryRequest) -> QueryResponse:
        """Process a validated user query and return a structured response."""
        ...


class PlaceholderAIPipelineService:
    """Default stub returning the agreed placeholder contract until AI is wired."""

    async def generate_answer(self, request: QueryRequest) -> QueryResponse:
        logger.info(
            "Using placeholder AI service for language=%s (query_len=%d)",
            request.language,
            len(request.query),
        )
        return QueryResponse(
            success=True,
            answer=PLACEHOLDER_ANSWER,
            language=request.language,
            sources=[],
            is_mock=True,
            error=None,
        )


class HttpAIPipelineService:
    """HTTP bridge for forwarding queries to the AI team's standalone service."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/query"
        self._api_key = api_key
        self._timeout = timeout_seconds

    async def generate_answer(self, request: QueryRequest) -> QueryResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    self._endpoint,
                    json=request.model_dump(exclude_none=True),
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            logger.error("AI service request timed out after %.1fs", self._timeout)
            raise UpstreamTimeoutError("AI service timed out.") from exc
        except httpx.RequestError as exc:
            logger.error("Failed to reach AI service: %s", exc.__class__.__name__)
            raise ServiceUnavailableError(
                "AI service is currently unreachable."
            ) from exc

        if response.status_code >= 500:
            raise ServiceUnavailableError(
                f"AI service returned server error ({response.status_code})."
            )
        if not response.is_success:
            raise UpstreamIntegrationError(
                f"AI service rejected the request ({response.status_code})."
            )

        try:
            payload = response.json()
            return QueryResponse.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            logger.error("Invalid payload received from AI service: %s", exc)
            raise UpstreamIntegrationError(
                "AI service returned an unexpected response format."
            ) from exc


_LOCAL_ASSISTANT: Any = None
_ASSISTANT_LOCK = threading.Lock()


def resolve_ai_root() -> Path:
    """Locate the repo root containing scripts/ and models/adapter/ (YojanaSetu-AI first)."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[3], here.parents[4]):
        if (candidate / "scripts" / "infer.py").exists() and (candidate / "models" / "adapter").exists():
            return candidate
    return here.parents[3]


def _get_local_assistant() -> Any:
    global _LOCAL_ASSISTANT
    if _LOCAL_ASSISTANT is None:
        with _ASSISTANT_LOCK:
            if _LOCAL_ASSISTANT is None:
                ai_root = resolve_ai_root()
                scripts_dir = ai_root / "scripts"
                if str(scripts_dir) not in sys.path:
                    sys.path.insert(0, str(scripts_dir))
                # Use local HF cache offline when already present; allow HF Hub download on fresh deploys
                hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct"
                is_cached = hf_cache.exists()
                offline_flag = os.getenv("HF_HUB_OFFLINE", "1" if is_cached else "0") == "1"
                if offline_flag:
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
                    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                from infer import MarathiSchemeAssistant

                _LOCAL_ASSISTANT = MarathiSchemeAssistant(
                    adapter_dir=ai_root / "models" / "adapter",
                    offline=offline_flag,
                )
    return _LOCAL_ASSISTANT


class LocalMarathiAIPipelineService:
    """In-process adapter connecting our fine-tuned Marathi/English RAG model."""

    async def generate_answer(self, request: QueryRequest) -> QueryResponse:
        assistant = _get_local_assistant()
        res = assistant.answer(request.query, top_k=3, target_language=request.language)
        sources = []
        for meta in res.get("top_schemes_meta", []):
            raw_url = meta.get("official_url") or ""
            valid_url = raw_url if raw_url.startswith("http") else None
            raw_score = meta.get("score")
            clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
            sources.append(
                SourceReference(
                    title=meta["name"],
                    url=valid_url,
                    snippet=f"Scheme ID: {meta['id']} | As of: {meta['as_of']}",
                    score=clamped_score,
                )
            )
        if not sources:
            raw_url = res.get("official_url") or ""
            valid_url = raw_url if raw_url.startswith("http") else None
            raw_score = res["top_3_candidates"][0][2] if res.get("top_3_candidates") else None
            clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
            sources = [
                SourceReference(
                    title=res["scheme_name"],
                    url=valid_url,
                    snippet=f"Scheme ID: {res['scheme_id']} | As of: {res['as_of']}",
                    score=clamped_score,
                )
            ]
        return QueryResponse(
            success=True,
            answer=res["answer"],
            language=res.get("query_language", request.language),
            sources=sources,
            is_mock=False,
            error=None,
        )


def get_ai_pipeline_service(
    settings: Settings = Depends(get_settings),
) -> AIPipelineService:
    """FastAPI dependency providing the active AI integration implementation."""
    if settings.is_ai_configured and settings.ai_service_url:
        api_key = (
            settings.ai_service_api_key.get_secret_value()
            if settings.ai_service_api_key
            else None
        )
        return HttpAIPipelineService(
            base_url=settings.ai_service_url,
            api_key=api_key,
            timeout_seconds=settings.ai_service_timeout_seconds,
        )
    adapter_dir = resolve_ai_root() / "models" / "adapter"
    if settings.app_env != "test" and adapter_dir.exists():
        return LocalMarathiAIPipelineService()
    return PlaceholderAIPipelineService()
