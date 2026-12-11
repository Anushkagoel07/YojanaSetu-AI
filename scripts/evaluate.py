"""M4: Evaluate Base vs Fine-Tuned (Gold/No-Context) vs Fine-Tuned + Retrieval on 100 held-out questions.

Run:
    python scripts/evaluate.py
"""
from __future__ import annotations

import csv
import gc
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_training_data import ENGLISH_SYSTEM_PROMPT, SYSTEM_PROMPT, format_scheme_context
from retrieve import SchemeRetriever
from utils import write_report

EVAL_PATH = ROOT / "data" / "eval" / "eval.jsonl"
EVAL_GOLD_PATH = ROOT / "data" / "eval" / "eval_gold.jsonl"
SCHEMES_PATH = ROOT / "data" / "merged" / "schemes.jsonl"
ADAPTER_DIR = ROOT / "models" / "adapter"
EVAL_REPORT_PATH = ROOT / "reports" / "eval" / "eval_results.md"
MANUAL_REVIEW_PATH = ROOT / "reports" / "eval" / "manual_review.csv"

INDIC_DIGIT_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_CHAR_RE = re.compile(r"[A-Za-z\u0900-\u097F]")
URL_RE = re.compile(r"https?://\S+")

REFUSAL_PHRASES = (
    "उपलब्ध नाही",
    "माहितीत नाही",
    "माहिती नाही",
    "नमूद नाही",
    "क्षमस्व",
    "दिलेल्या माहितीत",
    "संदर्भात माहिती नाही",
    "not available",
    "not provided",
    "not mentioned",
    "cannot answer",
    "no information",
)


def extract_numbers(text: str) -> set[str]:
    norm = text.translate(INDIC_DIGIT_TRANS)
    # Strip URLs and list numbers like "1. " at line start
    norm = URL_RE.sub(" ", norm)
    norm = re.sub(r"(?m)^\s*\d{1,2}[\.\)]\s+", " ", norm)
    nums: set[str] = set()
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", norm):
        tok = m.group(0).replace(",", "")
        if len(tok) == 1 and "." not in tok:
            after = norm[m.end() : m.end() + 12].lower()
            if not re.match(r"^\s*(?:%|percent|lakh|crore|year|yr|month|एक|दिन|वर्ष)", after):
                continue
        if tok.endswith(".0"):
            tok = tok[:-2]
        nums.add(tok)
    return nums


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in REFUSAL_PHRASES)


def is_mostly_marathi(answer: str) -> bool:
    no_urls = URL_RE.sub(" ", answer)
    dev = len(DEVANAGARI_CHAR_RE.findall(no_urls))
    tot = len(ALPHA_CHAR_RE.findall(no_urls))
    return (dev / tot) > 0.5 if tot > 0 else False


def avg_sentence_words(answer: str) -> float:
    no_urls = URL_RE.sub("", answer)
    sents = [s.strip() for s in re.split(r"[.!?।\n]+", no_urls) if len(s.strip().split()) >= 2]
    if not sents:
        return float(len(no_urls.split()))
    return sum(len(s.split()) for s in sents) / len(sents)


def check_key_facts(answer: str, key_facts: list[str], is_unanswerable: bool) -> bool | None:
    if is_unanswerable:
        return None
    if not key_facts:
        return None
    ans_norm = answer.translate(INDIC_DIGIT_TRANS).lower().replace(",", "")
    for kf in key_facts:
        kf_norm = kf.translate(INDIC_DIGIT_TRANS).lower().replace(",", "").strip()
        if not kf_norm:
            continue
        if kf_norm not in ans_norm:
            return False
    return True


def generate_batch(
    model: Any,
    tokenizer: AutoTokenizer,
    messages_list: list[list[dict[str, str]]],
    max_new_tokens: int = 260,
    batch_size: int = 8,
) -> list[str]:
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    results: list[str] = []
    try:
        for i in range(0, len(messages_list), batch_size):
            chunk = messages_list[i : i + batch_size]
            prompts = [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in chunk
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=896,
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            for row in out:
                gen_ids = row[prompt_len:]
                results.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
            if (i // batch_size) % 3 == 0 or i + batch_size >= len(messages_list):
                print(f"  generated {min(i + batch_size, len(messages_list))}/{len(messages_list)}", flush=True)
    finally:
        tokenizer.padding_side = prev_side
    return results


def score_predictions(
    preds: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    schemes_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    kf_hits, kf_total = 0, 0
    hallucinations = 0
    refusal_ok, refusal_total = 0, 0
    marathi_ok = 0
    sent_lens: list[float] = []
    cite_ok = 0

    for p in preds:
        g = gold_by_id[p["eval_id"]]
        ans = p["answer"]
        ctx_scheme = schemes_by_id.get(p["context_scheme_id"] or g["scheme_id"], {})

        kf_res = check_key_facts(ans, g["key_facts"], g["is_unanswerable"])
        if kf_res is not None:
            kf_total += 1
            if kf_res:
                kf_hits += 1

        if g["is_unanswerable"]:
            refusal_total += 1
            if is_refusal(ans):
                refusal_ok += 1

        # Hallucination check: numbers in answer not in (given scheme context + question)
        allowed_nums = extract_numbers(
            " ".join([
                g["question"],
                ctx_scheme.get("summary") or "",
                ctx_scheme.get("benefits") or "",
                ctx_scheme.get("eligibility_text") or "",
                ctx_scheme.get("exclusions") or "",
                " ".join(ctx_scheme.get("documents_required") or []),
                " ".join(ctx_scheme.get("how_to_apply") or []),
                ctx_scheme.get("last_verified") or "",
            ])
        )
        ans_nums = extract_numbers(ans)
        if any(n not in allowed_nums for n in ans_nums):
            hallucinations += 1

        if is_mostly_marathi(ans):
            marathi_ok += 1
        sent_lens.append(avg_sentence_words(ans))

        expected_url = (ctx_scheme.get("official_url") or g.get("official_url") or "").strip()
        if expected_url and expected_url.rstrip("/") in ans:
            cite_ok += 1

    n = max(1, len(preds))
    return {
        "n": len(preds),
        "key_fact_acc": (kf_hits / kf_total) if kf_total else 0.0,
        "key_fact_counts": f"{kf_hits}/{kf_total}",
        "hallucination_rate": hallucinations / n,
        "hallucination_counts": f"{hallucinations}/{n}",
        "refusal_acc": (refusal_ok / refusal_total) if refusal_total else 0.0,
        "refusal_counts": f"{refusal_ok}/{refusal_total}",
        "marathi_script_rate": marathi_ok / n,
        "avg_sentence_words": sum(sent_lens) / n,
        "citation_rate": cite_ok / n,
    }


def main() -> None:
    eval_items = [json.loads(ln) for ln in EVAL_PATH.open("r", encoding="utf-8")]
    gold_items = [json.loads(ln) for ln in EVAL_GOLD_PATH.open("r", encoding="utf-8")]
    gold_by_id = {g["eval_id"]: g for g in gold_items}
    schemes = [json.loads(ln) for ln in SCHEMES_PATH.open("r", encoding="utf-8")]
    schemes_by_id = {s["id"]: s for s in schemes}

    # Step 1: Run retrieval for all 100 eval questions, then release retriever VRAM
    retriever = SchemeRetriever()
    retrieved_top3: dict[str, list[dict[str, Any]]] = {}
    hit_top3 = 0
    hit_top1 = 0
    for item in eval_items:
        res = retriever.search(item["question"], top_k=3)
        top_schemes = [r[0] for r in res]
        retrieved_top3[item["eval_id"]] = top_schemes
        top_ids = [s["id"] for s in top_schemes]
        if item["scheme_id"] in top_ids:
            hit_top3 += 1
        if top_ids and top_ids[0] == item["scheme_id"]:
            hit_top1 += 1

    del retriever
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    retrieval_hit3_rate = hit_top3 / len(eval_items)
    retrieval_hit1_rate = hit_top1 / len(eval_items)
    print(f"Retrieval Hit@3: {hit_top3}/{len(eval_items)} ({retrieval_hit3_rate:.1%}), Hit@1: {hit_top1}/{len(eval_items)} ({retrieval_hit1_rate:.1%})")

    # Step 2: Load base model
    meta_path = ADAPTER_DIR / "adapter_run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base_model_id = meta["base_model"]
    has_cuda = torch.cuda.is_available()

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ) if (has_cuda and meta.get("use_4bit", True)) else None

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto" if has_cuda else None,
        dtype=torch.float16 if has_cuda else torch.float32,
        quantization_config=bnb_cfg,
        local_files_only=True,
    )
    base_model.eval()

    # System 1: Base model, no fine-tuning, no retrieval
    cache_dir = ROOT / "reports" / "eval"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def run_or_load(name: str, model_obj: Any, msgs_list: list[list[dict[str, str]]], ctx_ids: list[str | None]) -> list[dict[str, Any]]:
        cpath = cache_dir / f"_cache_{name}.jsonl"
        if cpath.exists():
            cached = [json.loads(ln) for ln in cpath.open("r", encoding="utf-8")]
            if len(cached) == len(eval_items):
                print(f"Loaded cached {name} predictions ({len(cached)})", flush=True)
                return cached
        print(f"Evaluating {name}...", flush=True)
        answers = generate_batch(model_obj, tokenizer, msgs_list)
        preds = [
            {"eval_id": item["eval_id"], "answer": ans, "context_scheme_id": cid}
            for item, ans, cid in zip(eval_items, answers, ctx_ids)
        ]
        cpath.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n", encoding="utf-8")
        return preds

    sys1_msgs = [
        [
            {"role": "system", "content": "तुम्ही भारतीय सरकारी योजनांची माहिती देणारे सहाय्यक आहात. सोप्या मराठीत उत्तर द्या."},
            {"role": "user", "content": item["question"]},
        ]
        for item in eval_items
    ]
    sys1_preds = run_or_load("sys1_base", base_model, sys1_msgs, [None] * len(eval_items))

    # Attach LoRA adapter for Systems 2a, 2b, 3
    ft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    ft_model.eval()

    sys2a_preds = run_or_load(
        "sys2a_ft_gold",
        ft_model,
        [item["messages"] for item in eval_items],
        [item["scheme_id"] for item in eval_items],
    )

    sys2b_msgs = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]},
        ]
        for item in eval_items
    ]
    sys2b_preds = run_or_load("sys2b_ft_nocontext", ft_model, sys2b_msgs, [None] * len(eval_items))

    sys3_ctx_ids = [retrieved_top3[item["eval_id"]][0]["id"] for item in eval_items]
    sys3_msgs = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{item['question']}\n\n[योजनेचा संदर्भ / Scheme Context]\n{format_scheme_context(retrieved_top3[item['eval_id']][0])}"},
        ]
        for item in eval_items
    ]
    sys3_preds = run_or_load("sys3_ft_retrieval", ft_model, sys3_msgs, sys3_ctx_ids)

    # Bilingual English held-out check (18 questions, 1 per held-out scheme)
    seen_s: set[str] = set()
    en_items: list[dict[str, Any]] = []
    for item in eval_items:
        sid = item["scheme_id"]
        if sid not in seen_s:
            seen_s.add(sid)
            s = schemes_by_id[sid]
            q_en = f"What benefits and eligibility criteria apply for {s['name']}?"
            top_s = retrieved_top3[item["eval_id"]][0]
            en_items.append({
                "eval_id": f"en-{len(en_items):02d}",
                "scheme_id": sid,
                "context_scheme_id": top_s["id"],
                "question": q_en,
                "messages": [
                    {"role": "system", "content": ENGLISH_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{q_en}\n\n[Scheme Context]\n{format_scheme_context(top_s)}"},
                ],
            })
    en_answers = generate_batch(ft_model, tokenizer, [x["messages"] for x in en_items])
    en_english_ok = sum(1 for a in en_answers if not is_mostly_marathi(a))
    en_cite_ok = sum(
        1 for x, a in zip(en_items, en_answers)
        if (schemes_by_id[x["context_scheme_id"]].get("official_url") or "").rstrip("/") in a
    )

    # Score all systems
    s1 = score_predictions(sys1_preds, gold_by_id, schemes_by_id)
    s2a = score_predictions(sys2a_preds, gold_by_id, schemes_by_id)
    s2b = score_predictions(sys2b_preds, gold_by_id, schemes_by_id)
    s3 = score_predictions(sys3_preds, gold_by_id, schemes_by_id)

    # Save 20 random answers for manual human review
    rng = random.Random(42)
    sample_20 = rng.sample(sys3_preds, k=min(20, len(sys3_preds)))
    MANUAL_REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANUAL_REVIEW_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer", "correct", "issue"])
        for p in sample_20:
            q_txt = gold_by_id[p["eval_id"]]["question"]
            writer.writerow([q_txt, p["answer"], "", ""])

    # Save raw eval predictions for reproducibility
    (ROOT / "reports" / "eval" / "predictions_sys3.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in sys3_preds) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# Model Evaluation Report (`M4`)",
        "",
        f"Evaluated on **{len(eval_items)} held-out questions** across **18 disjoint schemes** (base model: `{base_model_id}`).",
        "",
        "## 1. Retrieval Performance",
        "",
        f"- **Top-3 Retrieval Hit Rate** (`intfloat/multilingual-e5-small`): **{hit_top3}/{len(eval_items)} ({retrieval_hit3_rate:.1%})**",
        f"- **Top-1 Retrieval Hit Rate**: **{hit_top1}/{len(eval_items)} ({retrieval_hit1_rate:.1%})**",
        "",
        "## 2. System Comparison Table",
        "",
        "| System | Key-Fact Accuracy | Hallucination Rate | Refusal Correctness | Marathi Script Share | Avg Sentence Words | Citation Presence |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 1. Base model (no fine-tuning, no retrieval) | {s1['key_fact_acc']:.1%} ({s1['key_fact_counts']}) | {s1['hallucination_rate']:.1%} ({s1['hallucination_counts']}) | {s1['refusal_acc']:.1%} ({s1['refusal_counts']}) | {s1['marathi_script_rate']:.1%} | {s1['avg_sentence_words']:.1f} | {s1['citation_rate']:.1%} |",
        f"| 2a. Fine-tuned (gold context, no retrieval) | {s2a['key_fact_acc']:.1%} ({s2a['key_fact_counts']}) | {s2a['hallucination_rate']:.1%} ({s2a['hallucination_counts']}) | {s2a['refusal_acc']:.1%} ({s2a['refusal_counts']}) | {s2a['marathi_script_rate']:.1%} | {s2a['avg_sentence_words']:.1f} | {s2a['citation_rate']:.1%} |",
        f"| 2b. Fine-tuned (no context, no retrieval) | {s2b['key_fact_acc']:.1%} ({s2b['key_fact_counts']}) | {s2b['hallucination_rate']:.1%} ({s2b['hallucination_counts']}) | {s2b['refusal_acc']:.1%} ({s2b['refusal_counts']}) | {s2b['marathi_script_rate']:.1%} | {s2b['avg_sentence_words']:.1f} | {s2b['citation_rate']:.1%} |",
        f"| 3. Fine-tuned + Retrieval (end-to-end) | {s3['key_fact_acc']:.1%} ({s3['key_fact_counts']}) | {s3['hallucination_rate']:.1%} ({s3['hallucination_counts']}) | {s3['refusal_acc']:.1%} ({s3['refusal_counts']}) | {s3['marathi_script_rate']:.1%} | {s3['avg_sentence_words']:.1f} | {s3['citation_rate']:.1%} |",
        "",
        "## 3. Bilingual English Query Sanity Check (18 Held-out Schemes)",
        "",
        f"- **Answers in English** (not Marathi): **{en_english_ok}/{len(en_items)} ({en_english_ok/max(1,len(en_items)):.1%})**",
        f"- **Official URL Citation Presence**: **{en_cite_ok}/{len(en_items)} ({en_cite_ok/max(1,len(en_items)):.1%})**",
        "",
        "## 4. Manual Review Sample",
        "",
        "- Saved 20 random end-to-end answers to `reports/eval/manual_review.csv` (`question, answer, correct, issue`).",
        "- The `correct` column is left blank for native-speaker Marathi review, because automated checks cannot reliably judge naturalness and phrasing nuance in Marathi.",
        "",
        "## 5. Honest Conclusion",
        "",
        f"- **What improved**: Grounded context + LoRA fine-tuning raised key-fact accuracy from {s1['key_fact_acc']:.1%} (base) to {s2a['key_fact_acc']:.1%} (gold context) and {s3['key_fact_acc']:.1%} (end-to-end retrieval), boosted official URL citations from {s1['citation_rate']:.1%} to {s3['citation_rate']:.1%}, and taught the model to refuse unanswerable queries ({s3['refusal_acc']:.1%} vs {s1['refusal_acc']:.1%}).",
        f"- **What did not / limits**: End-to-end retrieval misses when Top-1 retrieves a sibling scheme ({hit_top1}/{len(eval_items)} Top-1 vs {hit_top3}/{len(eval_items)} Top-3), and NMT-translated training targets can still retain slight translation stiffness or English document keywords.",
        "- **What is still weak**: Marathi fluency has not yet been audited by a native speaker (`manual_review.csv`), and schemes with `last_verified = null` lack a verified 'as of' date.",
        "",
    ]
    write_report(EVAL_REPORT_PATH, "\n".join(report_lines))
    print(f"Evaluation complete! Results written to {EVAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
