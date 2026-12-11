"""24/7 Free Hugging Face Spaces entry point (Gradio SDK + ZeroGPU).

Deploy this folder (app.py + requirements.txt) to a Hugging Face Gradio Space:
  - Space SDK: Gradio (Blank)
  - Space Hardware: ZeroGPU Free
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import spaces  # Must be imported before torch/transformers on HF ZeroGPU

os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("APP_ENV", "production")
os.environ.setdefault("PREWARM_AI", "0")
os.environ.setdefault("CORS_ALLOW_CREDENTIALS", "false")
os.environ.setdefault("CORS_ORIGINS", "*")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

REPO_URL = "https://github.com/KalashMaheshwari/YojanaSetu-AI.git"
HERE = Path(__file__).resolve().parent
REPO_DIR = HERE / "YojanaSetu-AI"

if not (REPO_DIR / "backend" / "app" / "main.py").exists():
    if (HERE.parent / "backend" / "app" / "main.py").exists():
        REPO_DIR = HERE.parent
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)

BACKEND_DIR = REPO_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.services.ai_pipeline import _get_local_assistant  # noqa: E402


@spaces.GPU(duration=20)
def gradio_ask(question: str, language: str) -> tuple[str, dict[str, Any]]:
    if not question or not question.strip():
        return "Please enter a question.", {
            "success": False,
            "answer": None,
            "language": language or "en",
            "sources": [],
            "is_mock": False,
            "error": {"code": "EMPTY_QUERY", "message": "Please enter a question."},
        }

    assistant = _get_local_assistant()
    assistant.ensure_cuda_if_available()
    res = assistant.answer(question.strip(), top_k=3, target_language=language or None)

    sources: list[dict[str, Any]] = []
    for meta in res.get("top_schemes_meta", []):
        raw_url = meta.get("official_url") or ""
        valid_url = raw_url if raw_url.startswith("http") else None
        raw_score = meta.get("score")
        clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
        sources.append({
            "title": meta["name"],
            "url": valid_url,
            "snippet": f"Scheme ID: {meta['id']} | As of: {meta['as_of']}",
            "score": clamped_score,
        })

    if not sources and res.get("scheme_id") not in (None, "none"):
        raw_url = res.get("official_url") or ""
        valid_url = raw_url if raw_url.startswith("http") else None
        raw_score = res["top_3_candidates"][0][2] if res.get("top_3_candidates") else None
        clamped_score = min(1.0, max(0.0, float(raw_score))) if raw_score is not None else None
        sources = [{
            "title": res["scheme_name"],
            "url": valid_url,
            "snippet": f"Scheme ID: {res['scheme_id']} | As of: {res['as_of']}",
            "score": clamped_score,
        }]

    payload = {
        "success": True,
        "answer": res["answer"],
        "language": res.get("query_language", language or "en"),
        "sources": sources,
        "is_mock": False,
        "error": None,
    }
    return res["answer"], payload


with gr.Blocks(title="YojanaSetu AI — Backend & Test Console") as demo:
    gr.Markdown(
        "# YojanaSetu AI — Multilingual Government Welfare Scheme Assistant\n"
        "Connected API endpoint active at `/gradio_api/call/gradio_ask` for the Vercel frontend."
    )
    with gr.Row():
        q_in = gr.Textbox(
            label="Question (English / Hindi / Marathi)",
            placeholder="e.g. What schemes are available for farmers? / सुकन्या समृद्धि क्या है?",
            lines=2,
        )
        lang_in = gr.Radio(["en", "hi", "mr"], value="en", label="Response Language")
    btn = gr.Button("Ask YojanaSetu AI", variant="primary")
    ans_out = gr.Textbox(label="Answer", lines=10)
    json_out = gr.JSON(label="Structured API Response", visible=False)
    btn.click(fn=gradio_ask, inputs=[q_in, lang_in], outputs=[ans_out, json_out], api_name="gradio_ask")

app = gr.mount_gradio_app(fastapi_app, demo, path="/")


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")
    if _is_port_in_use(port):
        for candidate in (7861, 7862, 8000, 8080):
            if not _is_port_in_use(candidate):
                port = candidate
                break
    uvicorn.run(app, host="0.0.0.0", port=port)
