# Model & Tech Stack Decision (`M1`)

## 1. Candidate Base Models Comparison (< 4B Parameters, Instruction-Tuned, Multilingual)

| Model | Params | Marathi Support | License & HF Access | Approx. VRAM (Inference / QLoRA Train) | Fit for 6 GB RTX 4050 |
|---|---:|---|---|---|---|
| **`Qwen/Qwen2.5-1.5B-Instruct`** | 1.54B | Lossless Devanagari tokenization (52 tokens on sample Marathi query); multilingual instruction-tuned (29+ languages) | **Apache-2.0** (commercial & research allowed; **ungated**) | ~3.1 GB FP16 / ~1.8 GB 4-bit; ~4.2–4.8 GB QLoRA training | **Good** (safe margin with ~0.8 GB used by Windows display) |
| **`Qwen/Qwen3-1.7B`** | 1.7B | Lossless Devanagari tokenization (52 tokens); multilingual instruction-tuned (emits `<think>` blocks unless disabled) | **Apache-2.0** (commercial & research allowed; **ungated**) | ~3.5 GB FP16 / ~2.0 GB 4-bit; ~4.8–5.3 GB QLoRA training | Tighter margin; extra `<think>` formatting complexity |
| **`google/gemma-2-2b-it`** | 2.6B | Strong multilingual Devanagari support (256k vocab) | **Gemma License** (commercial/research with use restrictions; **manual gated** — requires HF login + approval) | ~5.2 GB FP16 / ~2.6 GB 4-bit; ~5.6–6.0 GB QLoRA training | Blocked offline/without `HF_TOKEN` & tight on 6 GB VRAM |

*(Also checked `meta-llama/Llama-3.2-3B-Instruct`: 3.2B, Llama 3.2 Community License, manual-gated on HF, ~6+ GB training VRAM; and `Qwen/Qwen2.5-3B-Instruct`: Qwen Research License — non-commercial.)*

## 2. Chosen Base Model & Justification

**Chosen Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`

It is Apache-2.0 licensed, completely ungated on Hugging Face (requiring no manual login token), and provides verified lossless Marathi Devanagari tokenization. At 1.54B parameters, 4-bit QLoRA fine-tuning and inference fit safely within the ~5.2 GB free VRAM on our 6 GB RTX 4050 Laptop GPU. Unlike Qwen3, it responds directly without extra `<think>` reasoning traces, which makes short, grounded Marathi answers easier and faster to enforce.

## 3. Fallback Model (Smaller / Free Colab Safe)

**Fallback Model:** `Qwen/Qwen2.5-0.5B-Instruct` (0.49B parameters, Apache-2.0, ungated, ~1.1 GB FP16 / < 2.5 GB QLoRA training VRAM; runs easily on free Colab T4 or CPU if needed).

## 4. Documented Tech Stack Adjustments (Part C)

1. **Marathi Translation (`IndicTrans2` → `facebook/nllb-200-distilled-600M` / `Helsinki-NLP/opus-mt-en-mr`)**:
   - `ai4bharat/indictrans2-en-indic-dist-200M` and `ai4bharat/indictrans2-en-indic-1B` are gated on Hugging Face (`gated=auto`) and require an authenticated `HF_TOKEN`, which is not configured in this environment (and Adaption credits are unavailable).
   - Therefore, we use **`facebook/nllb-200-distilled-600M`** (`eng_Latn` → `mar_Deva`, ungated; CC-BY-NC-4.0 for translation generation) or **`Helsinki-NLP/opus-mt-en-mr`** (Apache-2.0, ungated) as our local offline translator, and record the exact translator in every data report.
2. **Retrieval Model (`intfloat/multilingual-e5-small`)**:
   - Chosen over `BAAI/bge-m3` (~2.2 GB) so the retriever stays lightweight (~470 MB, MIT license, ungated) alongside the LLM on a 6 GB GPU, using numpy cosine similarity (or FAISS) with `rank_bm25` as fallback.
