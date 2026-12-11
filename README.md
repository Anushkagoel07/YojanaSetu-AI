# YojanaSetu AI — Multilingual Indian Government Welfare Scheme Assistant

**Track 03 – AI for Social Impact & Regional Innovation (PS 03: Regional Language AI for Essential Public Information)**

YojanaSetu AI is a grounded, multilingual AI assistant that helps citizens discover Indian central and state government welfare schemes and get accurate answers about **eligibility, benefits, required documents, and application steps** in **Marathi (मराठी), Hindi (हिन्दी), and English**.

Instead of relying on parametric memorization—where wrong eligibility rules, benefit amounts, or dates can mislead real citizens—YojanaSetu AI retrieves verified records from a deduplicated database of **4,536 Indian government schemes** and generates simple, source-cited answers with official portal URLs and verification dates, refusing politely when information is unavailable.

---

## Live Architecture

- **Frontend (`frontend/`)**: React + TypeScript + Tailwind CSS (Vite), featuring English / हिन्दी / मराठी UI switching, structured scheme answer cards, clickable official source links, and browser Web Speech API voice input.
- **Backend API (`backend/`)**: Modular FastAPI service exposing `/health`, `/api/v1/config`, `/api/v1/query`, and `/api/v1/feedback`, wired directly to the local RAG + LLM pipeline (`app/services/ai_pipeline.py`).
- **AI / RAG Pipeline (`scripts/`, `models/`, `data/`)**:
  - **Dense Cross-Lingual Retrieval (`scripts/retrieve.py`)**: `intfloat/multilingual-e5-small` embeddings (`models/scheme_embeddings.npy`) + Devanagari alias expansion & Romanized fuzzy matching across 4,536 deduplicated schemes (`data/merged/schemes.jsonl`).
  - **Fine-Tuned Model (`models/adapter/`)**: QLoRA-tuned `Qwen/Qwen2.5-1.5B-Instruct` (`r=16`, `alpha=32`, 2 epochs, 1,390 training examples).
  - **Localization (`scripts/infer.py`)**: Offline `facebook/nllb-200-distilled-600M` translation (`eng_Latn` ↔ `hin_Deva` / `mar_Deva`) while preserving exact scheme names, numbers, dates, and URLs, plus routing for single-scheme overviews, multi-scheme list queries, greetings, out-of-scope refusals, and missing-fact refusals.
- **Speech Microservice (`speech/`, optional)**: Standalone FastAPI service (`onnx-asr` ASR, NMT translation, and Bodhan TTS).
- **Cloud Deployment Wrapper (`hf_space/`)**: Hugging Face Spaces Gradio + ZeroGPU entrypoint integrated with the Vercel frontend.

---

## Training & Evaluation Results

### Fine-Tuning Summary (`configs/train_lora.yaml`, `reports/training/run_2026-12-11.md`)
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 QLoRA via PEFT & TRL `SFTTrainer`)
- **Training Data**: `1,390` instruction examples across `220` training schemes (`877` NLLB-200 translated, `493` synthetic/persona, `20` fact-checked original QA pairs)
- **Hyperparameters**: Rank `16`, Alpha `32`, Dropout `0.05`, LR `2e-4` (cosine), Effective Batch Size `16`, Max Seq Length `1024`, Seed `42`, `2` epochs (`174` steps)
- **Final Training Loss**: `0.4804` (`3,725.29s` on NVIDIA RTX 4050)

### Held-Out Evaluation (`100` questions across `18` unseen schemes, `reports/eval/eval_results.md`)
- **Dense Retrieval Hit Rate**: `100.0%` (`100/100`) Top-3 | `98.0%` (`98/100`) Top-1

| System | Key-Fact Accuracy | Hallucination Rate | Refusal Correctness | Marathi Script Share | Citation Presence |
|---|---:|---:|---:|---:|---:|
| Base model (no fine-tuning, no retrieval) | 2.2% (1/46) | 19.0% (19/100) | 6.7% (1/15) | 79.0% | 0.0% |
| Fine-tuned (gold context, no retrieval) | 34.8% (16/46) | 2.0% (2/100) | 93.3% (14/15) | 97.0% | 71.0% |
| **Fine-tuned + Retrieval (End-to-End)** | **34.8% (16/46)** | **2.0% (2/100)** | **100.0% (15/15)** | **97.0%** | **69.0%** |

- **Bilingual English Sanity Check (`18` held-out schemes)**: `18/18` (`100.0%`) English answers with `18/18` (`100.0%`) official URL citations.

---

## Repository Structure

```text
YojanaSetu-AI/
├── backend/                 # FastAPI server, schemas, tests, AI pipeline adapter
│   ├── requirements.txt
│   └── requirements-ai.txt
├── frontend/                # React + Vite + Tailwind web application
├── speech/                  # Optional FastAPI ASR / Translation / TTS service
├── hf_space/                # Hugging Face Spaces (Gradio + ZeroGPU) deployment files
├── scripts/                 # Data pipeline, training, evaluation, retrieval & CLI inference
├── models/                  # Fine-tuned LoRA adapter, model card, and scheme embeddings
├── data/merged/             # Cleaned deduplicated scheme knowledge base (schemes.jsonl)
├── configs/                 # LoRA training YAML configuration
├── docs/                    # Project specification (PROJECT.md)
└── reports/                 # Inspection, data, training, validation & evaluation reports
```

---

## Local Installation & Setup

### Prerequisites
- **Python 3.10+** (tested on Python 3.12 / 3.14)
- **Node.js 18+** & **npm**
- **NVIDIA GPU** recommended (~4+ GB VRAM for 4-bit QLoRA + NLLB-200; automatically falls back to CPU when CUDA is unavailable)

### 1. Clone the Repository
```bash
git clone https://github.com/KalashMaheshwari/YojanaSetu-AI.git
cd YojanaSetu-AI
```

### 2. Install & Run the Backend + AI Model (Port `8000`)
```bash
cd backend
pip install -r requirements.txt
pip install -r requirements-ai.txt
```

Start the FastAPI server *(wait a few seconds for `"AI models pre-warmed and ready."` in logs; first launch downloads base Hugging Face weights for `Qwen/Qwen2.5-1.5B-Instruct`, `intfloat/multilingual-e5-small`, and `facebook/nllb-200-distilled-600M`)*:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Verify health in another terminal or browser:
- `http://localhost:8000/health`
- Swagger API Docs: `http://localhost:8000/docs`

### 3. Install & Run the Frontend (Port `5173`)
In a new terminal:
```bash
cd YojanaSetu-AI/frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser *(use Chrome or Edge if testing microphone voice input)*.

> **Production build / custom backend URL:** Create `frontend/.env` with `VITE_API_BASE_URL=http://localhost:8000` (or your deployed backend URL) and run `npm run build`.

### 4. Optional: Run the Speech Microservice (Port `8001`)
```bash
cd YojanaSetu-AI/speech
pip install -r requirements.txt
# Optional for /tts endpoint: set BODHAN_API_KEY in .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

---

## CLI Inference & Running Tests

### Offline CLI Query (`scripts/infer.py`)
```bash
python scripts/infer.py --question "पीएम किसान योजनेतून किती पैसे मिळतात?"
python scripts/infer.py --question "What schemes are available for farmers?" --lang en
python scripts/infer.py --question "सुकन्या समृद्धि क्या है?" --lang hi
```

### Run Backend Unit Tests (`54` tests)
```bash
cd backend
python -m pytest -q
```

### Production Deployment Summary
- **Frontend**: Deployed on **Vercel** (`Root Directory: frontend`, `VITE_API_BASE_URL=https://klshh-yojanasetuai.hf.space`).
- **Backend + AI**: Deployed 24/7 on **Hugging Face Spaces** (`hf_space/app.py` + `hf_space/requirements.txt` using Gradio SDK + ZeroGPU).
