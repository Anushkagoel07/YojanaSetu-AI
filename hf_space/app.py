"""24/7 Free Hugging Face Spaces entry point (Gradio SDK + FastAPI Backend).

Deploy this folder (app.py + requirements.txt) to a Hugging Face Gradio Space:
  - Space SDK: Gradio (Blank)
  - Space Hardware: ZeroGPU Free (or CPU Basic)

It auto-clones YojanaSetu-AI, exposes the FastAPI endpoints (/health, /api/v1/query)
for the Vercel React frontend, and serves a live Gradio test UI at /.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("APP_ENV", "production")
os.environ.setdefault("CORS_ALLOW_CREDENTIALS", "false")
os.environ.setdefault("CORS_ORIGINS", "*")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

try:
    import spaces  # type: ignore  # Must be imported before torch/gradio on ZeroGPU
except ImportError:
    spaces = None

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


def _gpu_decorator(fn):
    if spaces is not None:
        return spaces.GPU(duration=120)(fn)
    return fn


@_gpu_decorator
def gradio_ask(question: str, language: str) -> str:
    if not question or not question.strip():
        return "Please enter a question."
    assistant = _get_local_assistant()
    res = assistant.answer(question.strip(), top_k=3, target_language=language)
    return res["answer"]


with gr.Blocks(title="YojanaSetu AI — Backend & Test Console") as demo:
    gr.Markdown(
        "# YojanaSetu AI — Multilingual Government Welfare Scheme Assistant\n"
        "FastAPI endpoints active at `/health` and `/api/v1/query` for the Vercel frontend."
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
    btn.click(fn=gradio_ask, inputs=[q_in, lang_in], outputs=ans_out)

app = gr.mount_gradio_app(fastapi_app, demo, path="/")


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    env_ports = {k: v for k, v in os.environ.items() if "PORT" in k or "GRADIO" in k}
    print("HF Space env ports/gradio:", env_ports, flush=True)

    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")
    if _is_port_in_use(port):
        # Fallback if a ZeroGPU sidecar/SSR proxy already occupies 7860
        for candidate in (7861, 7862, 8000, 8080):
            if not _is_port_in_use(candidate):
                print(f"Port {port} already in use; binding uvicorn to {candidate}", flush=True)
                port = candidate
                break
    uvicorn.run(app, host="0.0.0.0", port=port)
