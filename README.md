<div align="center">

<img src="assets/banner.svg" alt="YojanaSetu AI banner" width="100%">

### 🇮🇳 Multilingual Indian Government Welfare Scheme Assistant

**🏆 Track 03: AI for Social Impact & Regional Innovation**<br>
*PS 03: Regional Language AI for Essential Public Information*

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

![Schemes](https://img.shields.io/badge/📚_Schemes-4%2C536-ff9933?style=flat-square)
![Retrieval](https://img.shields.io/badge/🎯_Top--3_Retrieval-100%25-22c55e?style=flat-square)
![Refusal](https://img.shields.io/badge/🛡️_Refusal_Correctness-100%25-8b5cf6?style=flat-square)
![Hallucination](https://img.shields.io/badge/🧠_Hallucination_Rate-2%25-ef4444?style=flat-square)

[**✨ Features**](#-features) •
[**🏗️ Architecture**](#️-architecture) •
[**📊 Results**](#-training--evaluation) •
[**🚀 Setup**](#-quick-start) •
[**🤗 Backend Space**](https://klshh-yojanasetuai.hf.space)

</div>

---

## 💡 What is YojanaSetu AI?

YojanaSetu AI is a **grounded, multilingual AI assistant** that helps citizens discover central and state government welfare schemes and get accurate answers in **मराठी, हिन्दी and English**.

| ✅ Eligibility | 🎁 Benefits | 📄 Documents | 📝 Application Steps |
|:---:|:---:|:---:|:---:|
| Who can apply | What you get | What to keep ready | How to apply |

> [!IMPORTANT]
> Wrong eligibility rules, benefit amounts or dates can mislead real citizens. So instead of relying on model memory, YojanaSetu AI **retrieves verified records** from a deduplicated database of **4,536 schemes**, cites official portal URLs with verification dates, and **politely refuses** when information is unavailable.

---

## ✨ Features

| | Feature | Details |
|:---:|---|---|
| 🌐 | **Trilingual UI** | Switch between English, हिन्दी and मराठी |
| 🎙️ | **Voice input** | Browser Web Speech API |
| 🗂️ | **Scheme answer cards** | Structured answers with clickable official links |
| 🔎 | **Cross-lingual search** | Devanagari alias expansion and Romanized fuzzy matching |
| 🛡️ | **Safe refusals** | Handles out-of-scope and missing-fact questions |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["🧑 Citizen<br/>text or voice"] --> B["⚛️ React Frontend"]
    B --> C["⚡ FastAPI Backend"]
    C --> D["🔎 E5 Retrieval"]
    K[("📚 4,536 Schemes")] --> D
    D --> E["🧠 Fine-tuned Qwen 2.5"]
    E --> F["🌐 NLLB-200<br/>Localization"]
    F --> G["✅ Cited Answer"]

    classDef user fill:#ff9933,stroke:#c2410c,color:#111
    classDef app fill:#2563eb,stroke:#1e3a8a,color:#fff
    classDef ai fill:#7c3aed,stroke:#4c1d95,color:#fff
    classDef done fill:#16a34a,stroke:#14532d,color:#fff
    class A user
    class B,C app
    class D,E,F,K ai
    class G done
```

| Layer | Folder | What's inside |
|---|---|---|
| 🎨 **Frontend** | `frontend/` | React + TypeScript + Tailwind CSS (Vite) |
| ⚙️ **Backend API** | `backend/` | FastAPI: `/health`, `/api/v1/config`, `/api/v1/query`, `/api/v1/feedback`, wired to `app/services/ai_pipeline.py` |
| 🔎 **Retrieval** | `scripts/retrieve.py` | `intfloat/multilingual-e5-small` embeddings (`models/scheme_embeddings.npy`) over `data/merged/schemes.jsonl` |
| 🧠 **LLM** | `models/adapter/` | QLoRA-tuned `Qwen/Qwen2.5-1.5B-Instruct` |
| 🌐 **Localization** | `scripts/infer.py` | Offline `facebook/nllb-200-distilled-600M` (`eng_Latn` ↔ `hin_Deva` / `mar_Deva`), preserving names, numbers, dates and URLs; routes overviews, lists, greetings and refusals |
| 🗣️ **Speech** *(optional)* | `speech/` | `onnx-asr` ASR, NMT translation, Bodhan TTS |
| ☁️ **Deployment** | `hf_space/` | Hugging Face Spaces (Gradio + ZeroGPU) |

---

## 📊 Training & Evaluation

<details open>
<summary><b>🔧 Fine-tuning summary</b></summary>
<br>

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | 4-bit NF4 QLoRA (PEFT + TRL `SFTTrainer`) |
| Training data | 1,390 examples across 220 schemes (877 NLLB-200 translated, 493 synthetic/persona, 20 fact-checked original QA pairs) |
| Hyperparameters | Rank 16, Alpha 32, Dropout 0.05, LR 2e-4 (cosine) |
| Batch / Sequence | Effective batch 16, max length 1024 |
| Run | 2 epochs, 174 steps, seed 42 |
| Final training loss | **0.4804** (3,725.29 s on NVIDIA RTX 4050) |

Details: `configs/train_lora.yaml`, `reports/training/run_2026-12-11.md`

</details>

### 🎯 Held-out evaluation
*100 questions across 18 unseen schemes*

**Dense retrieval hit rate:** 🥇 Top-1 **98%** (98/100) • 🥉 Top-3 **100%** (100/100)

| System | Key-Fact Accuracy | Hallucination Rate | Refusal Correctness | Marathi Script Share | Citation Presence |
|---|:---:|:---:|:---:|:---:|:---:|
| 🔴 Base model (no fine-tuning, no retrieval) | 2.2% (1/46) | 19.0% (19/100) | 6.7% (1/15) | 79.0% | 0.0% |
| 🟡 Fine-tuned (gold context, no retrieval) | 34.8% (16/46) | 2.0% (2/100) | 93.3% (14/15) | 97.0% | 71.0% |
| 🟢 **Fine-tuned + Retrieval (end-to-end)** | **34.8% (16/46)** | **2.0% (2/100)** | **100.0% (15/15)** | **97.0%** | **69.0%** |

🔤 **Bilingual English sanity check** (18 held-out schemes): **18/18** English answers, **18/18** official URL citations.

Full report: `reports/eval/eval_results.md`

---

## 🚀 Quick Start

### 📋 Prerequisites
- 🐍 **Python 3.10+** (tested on 3.12 / 3.14)
- 🟢 **Node.js 18+** and **npm**
- 🎮 **NVIDIA GPU** recommended (~4+ GB VRAM for 4-bit QLoRA + NLLB-200; falls back to CPU)

### 1️⃣ Clone the repository
```bash
git clone https://github.com/KalashMaheshwari/YojanaSetu-AI.git
cd YojanaSetu-AI
```

### 2️⃣ Run the backend + AI model (port `8000`)
```bash
cd backend
pip install -r requirements.txt
pip install -r requirements-ai.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> [!NOTE]
> Wait for `"AI models pre-warmed and ready."` in the logs. The first launch downloads the base weights for Qwen, E5 and NLLB-200 from Hugging Face.

🩺 Health check: `http://localhost:8000/health` • 📘 Swagger docs: `http://localhost:8000/docs`

### 3️⃣ Run the frontend (port `5173`)
In a new terminal:
```bash
cd YojanaSetu-AI/frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** (use Chrome or Edge for microphone input).

<details>
<summary><b>🏭 Production build / custom backend URL</b></summary>
<br>

Create `frontend/.env` with `VITE_API_BASE_URL=http://localhost:8000` (or your deployed backend URL), then run `npm run build`.

</details>

<details>
<summary><b>🗣️ Optional: speech microservice (port <code>8001</code>)</b></summary>
<br>

```bash
cd YojanaSetu-AI/speech
pip install -r requirements.txt
# Optional for /tts endpoint: set BODHAN_API_KEY in .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

</details>

---

## 🧪 CLI Inference & Tests

```bash
python scripts/infer.py --question "पीएम किसान योजनेतून किती पैसे मिळतात?"
python scripts/infer.py --question "What schemes are available for farmers?" --lang en
python scripts/infer.py --question "सुकन्या समृद्धि क्या है?" --lang hi
```

Backend unit tests (**54 tests**):
```bash
cd backend
python -m pytest -q
```

---

## ☁️ Deployment

| Part | Platform | Config |
|---|---|---|
| 🎨 Frontend | **Vercel** | Root directory `frontend`, `VITE_API_BASE_URL=https://klshh-yojanasetuai.hf.space` |
| 🧠 Backend + AI | **Hugging Face Spaces** (24/7) | `hf_space/app.py` + `hf_space/requirements.txt` (Gradio SDK + ZeroGPU) |

---

## 📁 Repository Structure

```text
YojanaSetu-AI/
├── backend/       # FastAPI server, schemas, tests, AI pipeline adapter
├── frontend/      # React + Vite + Tailwind web app
├── speech/        # Optional ASR / Translation / TTS service
├── hf_space/      # Hugging Face Spaces (Gradio + ZeroGPU) files
├── scripts/       # Data pipeline, training, evaluation, retrieval, CLI
├── models/        # LoRA adapter, model card, scheme embeddings
├── data/merged/   # Deduplicated scheme knowledge base
├── configs/       # LoRA training config
├── docs/          # Project specification (PROJECT.md)
└── reports/       # Data, training, validation and evaluation reports
```

---

<div align="center">

### 🌉 *Bridging citizens and schemes, in their own language*

⭐ **If you find this project useful, give it a star!** ⭐

</div>
