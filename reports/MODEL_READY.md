# Model Packaging Readiness (`M5`)

## Summary
Phase 1 (the model, bilingual Marathi+English grounded QA, evaluation, offline CLI, and a temporary testing-only backend/UI) is complete and verified. No speech module or production frontend/backend integration was started.

## Artifacts Produced
- **Project Brief**: `docs/PROJECT.md`
- **Environment & Model Decisions**: `reports/environment.md`, `reports/model_decision.md`
- **Training & Held-out Eval Data**:
  - `data/train/train.jsonl` (**1,390** bilingual Marathi+English examples from **220** schemes; zero overlap with eval)
  - `data/eval/eval.jsonl` & `data/eval/eval_gold.jsonl` (**100** held-out Marathi questions across **18** disjoint schemes)
  - `reports/data_report.md`
- **Fine-Tuned Adapter & Training Logs**:
  - `configs/train_lora.yaml`
  - `scripts/train_lora.py`
  - `models/adapter/` (4-bit QLoRA on `Qwen/Qwen2.5-1.5B-Instruct`, rank 16, 2 epochs / 174 steps, `completion_only_loss=True`, final loss `0.480378`)
  - `models/MODEL_CARD.md`
  - `reports/training/loss.csv`, `reports/training/run_2026-12-11.md`
- **Retrieval & Evaluation**:
  - `scripts/retrieve.py` (`intfloat/multilingual-e5-small` + cached `models/scheme_embeddings.npy` + Devanagari alias/transliteration bridge)
  - `scripts/evaluate.py`
  - `reports/eval/eval_results.md`, `reports/eval/manual_review.csv`
- **Offline CLI & Temporary Testing App**:
  - `scripts/infer.py` (tested offline with `HF_HUB_OFFLINE=1`; auto-routes Marathi vs English queries)
  - `scripts/sample_questions.txt` → `reports/eval/sample_outputs.md`
  - `testing_app/server.py`, `testing_app/index.html`, `testing_app/README.md` (standalone temporary FastAPI + HTML testing UI)

## How to Run
- **CLI**: `python scripts/infer.py --question "PM-KISAN योजनेतून शेतकऱ्यांना किती पैसे मिळतात?"`
- **Temporary Testing Web UI**: `python testing_app/server.py` → open `http://127.0.0.1:8000`
