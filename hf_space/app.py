"""24/7 Free Hugging Face Spaces entry point (Gradio SDK + FastAPI Backend).

Deploy this folder (app.py + requirements.txt) to a free Hugging Face Space:
  - Space SDK: Gradio
  - Space Hardware: CPU Basic (Free, 16 GB RAM, 2 vCPU)

It auto-clones YojanaSetu-AI, exposes the FastAPI endpoints (/health, /api/v1/query)
for the Vercel React frontend, and serves a live Gradio test UI at /.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("APP_ENV", "production")
os.environ.setdefault("CORS_ALLOW_CREDENTIALS", "false")
os.environ.setdefault("CORS_ORIGINS", "*")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

REPO_URL = "https://github.com/KalashMaheshwari/YojanaSetu-AI.git"
HERE = Path(__file__).resolve().parent
REPO_DIR = HERE / "YojanaSetu-AI"

# If uploaded standalone to HF Spaces, clone the repo automatically
if not (REPO_DIR / "backend" / "app" / "main.py").exists():
    # Check if running directly inside cloned repo root/hf_space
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

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
