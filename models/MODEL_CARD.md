# Model Card: Marathi Government Welfare Scheme QA Adapter

## Model Details
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, instruction-tuned, multilingual)
- **Adapter Type**: QLoRA (4-bit NF4 base, LoRA rank `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`)
- **Base Model License**: Apache-2.0 (`ungated`)
- **Artifact Path**: `models/adapter/`
- **Training Run**: 2 epochs (`174` steps, `max_seq_length=1024`, `completion_only_loss=True`, effective batch size `16`, cosine LR `2e-4`, seed `42`, final training loss `0.480378`)

## Training Data & Sources
- **Scheme Ground Truth Database**: `data/merged/schemes.jsonl` (**4,536** deduplicated Indian central and state welfare schemes from MyScheme-derived catalogs, with `indian-government-schemes-2025` under `cc-by-4.0` and `MyScheme India 4670` / `AarogyaMitra` / `updated_data` / `indian_government_schemes_enriched` under `not stated` license).
- **Training Split**: `data/train/train.jsonl` (**1,390** bilingual Marathi+English instruction-chat examples across `220` training schemes; **877** translated to Marathi via `facebook/nllb-200-distilled-600M` (`eng_Latn -> mar_Deva`), **493** synthetic Marathi refusal/null-field/user-persona and grounded English examples, and **20** fact-verified Indic QA pairs from `qa_pairs.jsonl`).
- **Held-out Evaluation Split**: `100` Marathi questions across `18` completely disjoint schemes (`data/eval/eval.jsonl`, `data/eval/eval_gold.jsonl`), plus an `18`-question English held-out check, excluded from all training.

## Intended Use
- **Primary Task**: Grounded bilingual (Marathi and English) question answering for Indian government welfare schemes inside a Retrieval-Augmented Generation (RAG) pipeline (`scripts/infer.py`), matching the user's query language while citing official URLs and `"as of"` dates strictly from retrieved scheme context.
- **Refusal Behavior**: Trained to refuse politely when the retrieved context does not contain the answer or when fields are `null`.

## Data Limitations & Known Failures
- **NMT Artifacts**: Most Marathi training targets were translated from English scheme fields using `facebook/nllb-200-distilled-600M`; `43` of `1,390` training examples and `4` of `100` eval examples were flagged for numeric formatting differences (e.g., `"10th"` vs `"10"`, lakh/crore expansions, or hyphen drops) during NMT.
- **Unverified Active Status**: `4,536` scheme records in `schemes.jsonl` carry `status = "unknown"` (except `2` explicitly closed schemes in earlier subsets before enriched merging) because source portals lacked live verification dates; many schemes carry `last_verified = null`.
- **No Native Marathi Human Audit Yet**: Automated Devanagari and numeric checks were run, but fluency and dialectal naturalness require native Marathi reviewer verification (`reports/eval/manual_review.csv`).
- **Out-of-Scope**: Not intended for clinical healthcare advice, legal counsel, or ungrounded recall without retrieved scheme context.

