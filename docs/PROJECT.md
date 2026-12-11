# Project Brief: Regional Language AI for Essential Public Information (Marathi Welfare Schemes)

## PART A: THE PROBLEM STATEMENT (verbatim from the hackathon PDF)

AI BuildFest 2026 – Problem Statements
Hackathon Theme: Own Your AI – Train a Model That Solves a Real Problem.

Track 03 – AI for Social Impact & Regional Innovation
PS 03: Regional Language AI for Essential Public Information

Problem Description
India's linguistic diversity creates significant challenges in accessing essential information about healthcare, legal rights and government welfare schemes. Many individuals struggle to understand complex official information because it is not readily available in their preferred regional languages.

The challenge is to develop a domain-specific regional language AI model that can understand user queries and provide relevant, accessible and easy-to-understand information in an Indian regional language.

Expected Solution:
1. Support at least one Indian regional language.
2. Train a domain-specific model focused on healthcare, legal rights or government schemes.
3. Understand and process user queries in the selected language.
4. Generate relevant responses in simple and understandable language.
5. Make important public information more accessible to regional communities.

Objective: Build a trained regional language AI model that reduces language barriers and improves access to essential information.

---

## PART B: WHAT WE ARE BUILDING (our explanation)

We are building a Marathi-language assistant that answers questions about Indian government welfare schemes: who is eligible, what benefit they get, which documents to carry, and how to apply. Our domain is government schemes only. We are not covering healthcare or legal rights.

The core idea: the model does not memorise scheme facts. Scheme facts live in a database (`data/merged/schemes.jsonl`). At answer time, the system retrieves the relevant scheme record and the model writes a simple Marathi answer based only on that record, with the official URL and an "as of" date. Fine-tuning teaches the model three things: answer style in simple Marathi, answer only from the given context, and refuse politely when the context does not contain the answer.

Why this matters for judges: a trained model that is grounded, honest about uncertainty, and evaluated against a baseline. Accuracy and honesty matter more than size or features.

Current data status (know this before you start):
- `data/merged/schemes.jsonl` holds the scheme records. The last run turned 4,702 input rows into only 113 unique schemes. This is suspicious and is an open issue. Do not assume it is correct.
- `data/merged/qa_pairs.jsonl` holds question-answer pairs from community datasets. Their facts are NOT verified. Use them for style, and only trust facts that match a scheme record.
- Marathi news headline data (`train.csv`, `valid.csv` in `data/raw/marathi_news_headlines/`) is language-only. It is not about schemes. Do not use it as scheme training data. It may be used only to check Marathi script handling, if useful.
- Raw data in `data/raw/` is read-only. Never modify it.

---

## PART C: TECH STACK (use these unless you find a documented reason not to, and record any change in `reports/model_decision.md`)

- Language: Python 3.10+
- Data: pandas, pyarrow, json, BeautifulSoup
- Translation for Marathi: IndicTrans2 (AI4Bharat), or Adaption's Adaptive Data if credits are available. Record which was used for each record.
- Base model: a small instruction-tuned multilingual model under about 4 billion parameters (Qwen, Gemma, or Llama class). Confirm Marathi tokenizer support and the license before choosing.
- Fine-tuning: LoRA or QLoRA with Hugging Face Transformers, PEFT, TRL, and bitsandbytes. Unsloth is allowed if it works on the available hardware.
- Retrieval for evaluation: a simple multilingual embedding model (BGE-M3 or multilingual-e5), with FAISS or plain numpy cosine search. BM25 is an acceptable fallback.
- Experiment tracking: CSV or JSON logs under `reports/training/`. Weights & Biases is optional.
- Serving for local testing: a Python script (`scripts/infer.py`). No web server yet.
- Evaluation: Python scripts plus a markdown report.

Hardware: first detect the available GPU (`nvidia-smi`, `torch.cuda`). If there is no GPU, use a smaller model or document the Colab/Kaggle plan. Record the hardware in the report.
