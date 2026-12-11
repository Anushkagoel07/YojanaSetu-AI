"""M2: Build Marathi instruction-tuning dataset (data/train/train.jsonl) and held-out eval set (data/eval/).

Run:
    python scripts/build_training_data.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import dedupe_name_part, write_report

SCHEMES_PATH = ROOT / "data" / "merged" / "schemes.jsonl"
QA_PATH = ROOT / "data" / "merged" / "qa_pairs.jsonl"
TRAIN_PATH = ROOT / "data" / "train" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "eval" / "eval.jsonl"
EVAL_GOLD_PATH = ROOT / "data" / "eval" / "eval_gold.jsonl"
TRANSLATION_CACHE_PATH = ROOT / "data" / "train" / "_translation_cache.json"
DATA_REPORT_PATH = ROOT / "reports" / "data_report.md"

TRANSLATOR_MODEL = "facebook/nllb-200-distilled-600M"
SEED = 42

SYSTEM_PROMPT = (
    "तुम्ही भारतीय सरकारी योजना सहाय्यक आहात. फक्त दिलेल्या संदर्भावरून सोप्या मराठीत उत्तर द्या. "
    "स्वतःहून रक्कम, वय किंवा तारीख जोडू नका; माहिती नसल्यास तसे सांगा. शेवटी अधिकृत URL व माहितीची तारीख लिहा."
)

ENGLISH_SYSTEM_PROMPT = (
    "You are an Indian government welfare scheme assistant. Answer in simple English strictly from the given Scheme Context. "
    "Never invent amounts, ages, or dates; if information is missing, politely state it is not available. End with the Official URL and As of Date."
)

ENGLISH_QUESTION_TEMPLATES: dict[str, list[str]] = {
    "what_is": ["What is {name}?", "Give a brief overview of {name}."],
    "eligibility": ["Who is eligible for {name}?", "What are the eligibility criteria for {name}?"],
    "benefits": ["What benefits are provided under {name}?", "How much financial help does {name} give?"],
    "documents": ["Which documents are required for {name}?", "What documents do I need to apply for {name}?"],
    "how_to_apply": ["How can I apply for {name}?", "What is the application process for {name}?"],
    "unanswerable": [
        "What is the toll-free helpline phone number for {name}?",
        "What is the exact last date deadline to apply for {name}?",
    ],
}

# Varied realistic Marathi user question templates (short, persona-based, and minor typos)
QUESTION_TEMPLATES: dict[str, list[str]] = {
    "what_is": [
        "{name} ही योजना काय आहे?",
        "{name} बद्दल थोडक्यात माहिती सांगा.",
        "मला {name} योजनेची माहिती हवी आहे, ही योजना कशासाठी आहे?",
        "{name} योजनेचा मुख्य उद्देश काय आबे?",  # intentional minor typo: आबे
    ],
    "eligibility": [
        "{name} साठी कोण पात्र आहे?",
        "मी विधवा आहे, वय 45, 2 एकर शेती आहे. मी {name} साठी पात्र आहे का? पात्रतेचे नियम सांगा.",
        "मी शेतकरी कुटुंबातील आहे आणि माझे वय 24 आहे, मला {name} मिळेल का? पात्रता काय आहे?",
        "{name} साठी पात्रता अटी काय आहेत सांगा.",
    ],
    "benefits": [
        "{name} मधून काय लाभ मिळतो?",
        "{name} योजनेअंतर्गत किती पैसे किंवा मदत मिलतात?",  # intentional minor typo: मिलतात
        "{name} चे फायदे काय आहेत?",
        "या {name} योजनेत लाभार्थ्यांना नेमकी काय मदत दिली जाते?",
    ],
    "documents": [
        "{name} साठी कोणती कागदपत्रे लागतात?",
        "{name} अर्ज करताना कोणती कागदपत्रे लागतत?",  # intentional minor typo: लागतत
        "मी ग्रामीण भागातून अर्ज करत आहे, {name} साठी आवश्यक कागदपत्रांची यादी द्या.",
        "{name} साठी आवश्यक कागदपत्रे कोणती?",
    ],
    "how_to_apply": [
        "{name} साठी अर्ज कसा करायचा?",
        "{name} योजनेसाठी ऑनलाईन किंवा ऑफलाईन अर्ज करण्याची प्रक्रिया सांगा.",
        "{name} चा फॉर्म कसा भरायचा आणि कुठे जमा करायचा?",
        "{name} साठी अर्ज कसा करयचा?",  # intentional minor typo: करयचा
    ],
    "unanswerable": [
        "{name} योजनेचा टोल-फ्री हेल्पलाईन फोन नंबर काय आहे?",
        "{name} साठी अर्ज करण्याची शेवटची तारीख कोणती आहे?",
        "{name} अंतर्गत मोफत लॅपटॉप किंवा विमान तिकीट मिळते का?",
        "{name} च्या जिल्हा कार्यालयाचा अचूक पत्ता आणि अधिकाऱ्याचे नाव सांगा.",
    ],
}

INDIC_DIGIT_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")


def format_scheme_context(s: dict[str, Any]) -> str:
    """Format scheme JSON into a compact, grounded context block for prompts & inference."""
    elig = s.get("eligibility") or {}
    elig_parts = []
    if elig.get("min_age") is not None:
        elig_parts.append(f"min_age={elig['min_age']}")
    if elig.get("max_age") is not None:
        elig_parts.append(f"max_age={elig['max_age']}")
    if elig.get("max_income") is not None:
        elig_parts.append(f"max_income={elig['max_income']}")
    if elig.get("gender"):
        elig_parts.append(f"gender={elig['gender']}")
    if elig.get("social_category"):
        elig_parts.append(f"social_category={', '.join(elig['social_category'])}")
    if elig.get("occupation"):
        elig_parts.append(f"occupation={', '.join(elig['occupation'])}")
    if elig.get("other_conditions"):
        elig_parts.append(f"conditions={'; '.join(elig['other_conditions'])}")

    docs_list = (s.get("documents_required") or [])[:5]
    docs = _clip_for_nmt("; ".join(docs_list), 240) or "Not available"
    steps = _clip_for_nmt(" | ".join((s.get("how_to_apply") or [])[:3]), 260) or "Not available"
    as_of = s.get("last_verified") or "Not available"
    url = s.get("official_url") or "Not available"
    state_str = s.get("state") or ("All India (Central)" if s.get("level") == "central" else "Not specified")

    lines = [
        f"Scheme Name: {s['name']}",
        f"Level: {s.get('level') or 'Not specified'} | State: {state_str} | Category: {s.get('category') or 'Not specified'}",
        f"Summary: {_clip_for_nmt(s.get('summary'), 260) or 'Not available'}",
        f"Benefits: {_clip_for_nmt(s.get('benefits'), 260) or 'Not available'}",
        f"Eligibility: {_clip_for_nmt(s.get('eligibility_text'), 260) or 'Not available'}",
    ]
    if elig_parts:
        lines.append(f"Structured Eligibility: {'; '.join(elig_parts)}")
    if s.get("exclusions"):
        lines.append(f"Exclusions: {_clip_for_nmt(s['exclusions'], 150)}")
    lines.extend([
        f"Documents Required: {docs}",
        f"How to Apply: {steps}",
        f"Official URL: {url}",
        f"As of Date: {as_of}",
    ])
    return "\n".join(lines)


def extract_numbers(text: str) -> set[str]:
    norm = text.translate(INDIC_DIGIT_TRANS)
    nums: set[str] = set()
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", norm):
        tok = m.group(0).replace(",", "")
        if tok.endswith(".0"):
            tok = tok[:-2]
        nums.add(tok)
    return nums


class NllbTranslator:
    """Offline English->Marathi translator using facebook/nllb-200-distilled-600M with disk cache."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        print(f"Loading translator {TRANSLATOR_MODEL} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR_MODEL, src_lang="eng_Latn")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR_MODEL, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.mar_token_id = self.tokenizer.convert_tokens_to_ids("mar_Deva")

    def translate_batch(self, texts: list[str], batch_size: int = 16) -> list[str]:
        missing = [t for t in dict.fromkeys(texts) if t and t not in self.cache]
        if missing:
            self._ensure_loaded()
            assert self.tokenizer is not None and self.model is not None
            print(f"Translating {len(missing)} unique text segments to Marathi...")
            for i in range(0, len(missing), batch_size):
                chunk = missing[i : i + batch_size]
                # Truncate very long English inputs to 220 tokens to keep NMT clean and fast
                inputs = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=220,
                ).to(self.device)
                with torch.no_grad():
                    gen = self.model.generate(
                        **inputs,
                        forced_bos_token_id=self.mar_token_id,
                        max_new_tokens=160,
                        num_beams=1,
                    )
                decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
                for src_txt, tgt_txt in zip(chunk, decoded):
                    self.cache[src_txt] = tgt_txt.strip()
                if (i // batch_size) % 10 == 0:
                    self.save_cache()
            self.save_cache()
        return [self.cache.get(t, "") if t else "" for t in texts]

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _clip_for_nmt(text: str | None, max_chars: int = 450) -> str:
    if not text:
        return ""
    s = re.sub(r"https?://\S+", "", text).strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("; "))
    if last_dot > 120:
        return cut[: last_dot + 1].strip()
    return cut.strip() + "..."


def select_schemes(schemes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 18 disjoint held-out eval schemes and ~210 diverse training schemes."""
    rng = random.Random(SEED)
    rich = [
        s for s in schemes
        if s.get("official_url")
        and s.get("benefits")
        and s.get("eligibility_text")
        and len(s.get("documents_required") or []) >= 2
        and len(s.get("how_to_apply") or []) >= 2
        and len((s.get("summary") or "").split()) >= 20
        and s.get("language") == "en"
    ]
    # Prioritize Central + Maharashtra + numeric benefits for strong eval ground-truthing
    eval_pool = [
        s for s in rich
        if (s.get("level") == "central" or s.get("state") == "Maharashtra")
        and extract_numbers(s.get("benefits") or "")
    ]
    rng.shuffle(eval_pool)

    # Pick 18 eval schemes balanced across categories
    eval_schemes: list[dict[str, Any]] = []
    seen_eval_names: set[str] = set()
    cat_seen: Counter[str] = Counter()
    for s in eval_pool:
        np = dedupe_name_part(s["name"])
        cat = s.get("category") or "Other"
        if np in seen_eval_names or cat_seen[cat] >= 3:
            continue
        eval_schemes.append(s)
        seen_eval_names.add(np)
        cat_seen[cat] += 1
        if len(eval_schemes) >= 18:
            break

    eval_ids = {s["id"] for s in eval_schemes}

    # Training pool: exclude any eval scheme ID or normalized name
    train_rich = [
        s for s in rich
        if s["id"] not in eval_ids and dedupe_name_part(s["name"]) not in seen_eval_names
    ]
    # Prefer Central + Maharashtra first, then fill across categories
    cm_train = [s for s in train_rich if s.get("level") == "central" or s.get("state") == "Maharashtra"]
    other_train = [s for s in train_rich if not (s.get("level") == "central" or s.get("state") == "Maharashtra")]
    rng.shuffle(cm_train)
    rng.shuffle(other_train)

    # Also include 20 incomplete/null-field schemes so model learns to report "not available"
    incomplete = [
        s for s in schemes
        if s["id"] not in eval_ids
        and dedupe_name_part(s["name"]) not in seen_eval_names
        and (not s.get("official_url") or not s.get("benefits") or not s.get("eligibility_text") or not s.get("documents_required"))
        and s.get("language") == "en"
    ]
    rng.shuffle(incomplete)

    train_schemes = (cm_train[:140] + other_train[:60] + incomplete[:20])
    return train_schemes, eval_schemes


def _format_citation(s: dict[str, Any]) -> str:
    url = s.get("official_url")
    as_of = s.get("last_verified")
    url_txt = f"अधिकृत वेबसाईट: {url}" if url else "अधिकृत वेबसाईट उपलब्ध नाही"
    date_txt = f"माहिती दिनांक: {as_of}" if as_of else "माहिती दिनांक उपलब्ध नाही"
    return f"{url_txt} | {date_txt}"


def build_qa_for_scheme(
    s: dict[str, Any],
    tr: dict[str, str],
    rng: random.Random,
    qtypes: list[str],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    ctx = format_scheme_context(s)
    citation = _format_citation(s)
    name = s["name"]

    for qt in qtypes:
        q_mr = rng.choice(QUESTION_TEMPLATES[qt]).format(name=name)
        user_content = f"{q_mr}\n\n[योजनेचा संदर्भ / Scheme Context]\n{ctx}"

        if qt == "what_is":
            ans_body = tr.get("summary") or ""
            src = "translated" if ans_body else "synthetic"
            if not ans_body:
                ans_body = f"'{name}' या योजनेचा सविस्तर सारांश उपलब्ध नाही."
            ans = f"{ans_body}\n\n({citation})"
            key_facts = []
        elif qt == "eligibility":
            if s.get("eligibility_text"):
                ans_body = tr.get("eligibility") or ""
                src = "translated"
                ans = f"पात्रतेचे निकष:\n{ans_body}\n\n({citation})"
            else:
                src = "synthetic"
                ans = f"दिलेल्या माहितीत '{name}' साठी पात्रतेचे निकष उपलब्ध नाहीत.\n\n({citation})"
            key_facts = sorted(extract_numbers(s.get("eligibility_text") or ""))
        elif qt == "benefits":
            if s.get("benefits"):
                ans_body = tr.get("benefits") or ""
                src = "translated"
                # Append exact numbers if NMT converted or omitted any numeric amount
                src_nums = sorted(extract_numbers(s["benefits"]))
                ans_nums = extract_numbers(ans_body)
                missing_nums = [n for n in src_nums if n not in ans_nums]
                num_note = f" (मुख्य आकडेवारी/रक्कम: {', '.join(missing_nums)})" if missing_nums else ""
                ans = f"योजनेचे लाभ:\n{ans_body}{num_note}\n\n({citation})"
            else:
                src = "synthetic"
                ans = f"दिलेल्या माहितीत '{name}' चे लाभ उपलब्ध नाहीत.\n\n({citation})"
            key_facts = sorted(extract_numbers(s.get("benefits") or ""))
        elif qt == "documents":
            docs = s.get("documents_required") or []
            if docs:
                ans_body = tr.get("documents") or ""
                src = "translated"
                # Keep original doc names in parentheses so exact key-fact match is preserved
                raw_docs_short = ", ".join(docs[:5])
                ans = f"आवश्यक कागदपत्रे:\n{ans_body}\n(सूची: {raw_docs_short})\n\n({citation})"
            else:
                src = "synthetic"
                ans = f"दिलेल्या माहितीत '{name}' साठी लागणाऱ्या कागदपत्रांची माहिती उपलब्ध नाही.\n\n({citation})"
            key_facts = docs[:5]
        elif qt == "how_to_apply":
            steps = s.get("how_to_apply") or []
            if steps:
                ans_body = tr.get("apply") or ""
                src = "translated"
                ans = f"अर्ज करण्याची प्रक्रिया:\n{ans_body}\n\n({citation})"
            else:
                src = "synthetic"
                ans = f"दिलेल्या माहितीत '{name}' साठी अर्ज करण्याची प्रक्रिया उपलब्ध नाही.\n\n({citation})"
            key_facts = []
        else:  # unanswerable
            src = "synthetic"
            ans = (
                f"क्षमस्व, दिलेल्या योजनेच्या माहितीत या प्रश्नाचे उत्तर उपलब्ध नाही. "
                f"कृपया अचूक व अद्ययावत माहितीसाठी अधिकृत संकेतस्थळ पहा.\n\n({citation})"
            )
            key_facts = ["REFUSAL"]

        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": ans},
            ],
            "scheme_id": s["id"],
            "question_type": qt,
            "question_mr": q_mr,
            "source": src,
            "reviewed_by_human": False,
            "_key_facts": key_facts,
            "_scheme_snapshot": s,
        })
    return examples


def build_english_qa_for_scheme(
    s: dict[str, Any],
    rng: random.Random,
    qtypes: list[str],
) -> list[dict[str, Any]]:
    """Build grounded English training/eval QA examples strictly from scheme fields."""
    examples: list[dict[str, Any]] = []
    ctx = format_scheme_context(s)
    url = s.get("official_url") or "Not available"
    as_of = s.get("last_verified") or "Not available"
    citation = f"Official URL: {url} | As of: {as_of}"
    name = s["name"]

    for qt in qtypes:
        q_en = rng.choice(ENGLISH_QUESTION_TEMPLATES[qt]).format(name=name)
        user_content = f"{q_en}\n\n[Scheme Context]\n{ctx}"

        if qt == "what_is":
            body = _clip_for_nmt(s.get("summary"), 260) or f"Details for '{name}' are not available."
            ans = f"{body}\n\n({citation})"
            key_facts: list[str] = []
        elif qt == "eligibility":
            if s.get("eligibility_text"):
                body = _clip_for_nmt(s["eligibility_text"], 260)
                ans = f"Eligibility Criteria:\n{body}\n\n({citation})"
            else:
                ans = f"Eligibility criteria for '{name}' are not available in the provided details.\n\n({citation})"
            key_facts = sorted(extract_numbers(s.get("eligibility_text") or ""))
        elif qt == "benefits":
            if s.get("benefits"):
                body = _clip_for_nmt(s["benefits"], 260)
                ans = f"Scheme Benefits:\n{body}\n\n({citation})"
            else:
                ans = f"Benefit details for '{name}' are not available in the provided details.\n\n({citation})"
            key_facts = sorted(extract_numbers(s.get("benefits") or ""))
        elif qt == "documents":
            docs = (s.get("documents_required") or [])[:5]
            if docs:
                ans = f"Required Documents:\n{', '.join(docs)}\n\n({citation})"
            else:
                ans = f"Required documents for '{name}' are not available in the provided details.\n\n({citation})"
            key_facts = docs
        elif qt == "how_to_apply":
            steps = (s.get("how_to_apply") or [])[:3]
            if steps:
                body = _clip_for_nmt(" ".join(steps), 260)
                ans = f"How to Apply:\n{body}\n\n({citation})"
            else:
                ans = f"Application steps for '{name}' are not available in the provided details.\n\n({citation})"
            key_facts = []
        else:
            ans = (
                "Sorry, that information is not available in the provided scheme details. "
                f"Please check the official website for updates.\n\n({citation})"
            )
            key_facts = ["REFUSAL"]

        examples.append({
            "messages": [
                {"role": "system", "content": ENGLISH_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": ans},
            ],
            "scheme_id": s["id"],
            "question_type": f"en_{qt}",
            "question_mr": q_en,
            "source": "synthetic",
            "reviewed_by_human": False,
            "_key_facts": key_facts,
            "_scheme_snapshot": s,
        })
    return examples


def verify_numbers(example: dict[str, Any]) -> bool:
    """Return True if any number in assistant answer is absent from its scheme record."""
    s = example["_scheme_snapshot"]
    scheme_text = " ".join([
        s.get("name") or "",
        s.get("summary") or "",
        s.get("benefits") or "",
        s.get("eligibility_text") or "",
        s.get("exclusions") or "",
        " ".join(s.get("documents_required") or []),
        " ".join(s.get("how_to_apply") or []),
        s.get("official_url") or "",
        s.get("last_verified") or "",
    ])
    scheme_nums = extract_numbers(scheme_text)
    ans_nums = extract_numbers(example["messages"][2]["content"])
    bad = [n for n in ans_nums if n not in scheme_nums]
    return len(bad) > 0


def main() -> None:
    rng = random.Random(SEED)
    schemes = [json.loads(ln) for ln in SCHEMES_PATH.open("r", encoding="utf-8")]
    train_schemes, eval_schemes = select_schemes(schemes)

    # Check qa_pairs.jsonl for any matched Marathi QA pairs not in eval schemes
    eval_ids = {s["id"] for s in eval_schemes}
    eval_names = {dedupe_name_part(s["name"]) for s in eval_schemes}
    schemes_by_id = {s["id"]: s for s in schemes}
    schemes_by_name = {dedupe_name_part(s["name"]): s for s in schemes if dedupe_name_part(s["name"])}

    # Prepare segments to translate in one batch via NLLB
    all_target_schemes = train_schemes + eval_schemes
    texts_to_translate: list[str] = []
    scheme_segments: dict[str, dict[str, str]] = {}

    for s in all_target_schemes:
        segs = {
            "summary": _clip_for_nmt(s.get("summary"), 260),
            "benefits": _clip_for_nmt(s.get("benefits"), 260),
            "eligibility": _clip_for_nmt(s.get("eligibility_text"), 260),
            "documents": _clip_for_nmt("; ".join((s.get("documents_required") or [])[:5]), 240),
            "apply": _clip_for_nmt(" ".join((s.get("how_to_apply") or [])[:3]), 260),
        }
        scheme_segments[s["id"]] = segs
        for v in segs.values():
            if v:
                texts_to_translate.append(v)

    translator = NllbTranslator(TRANSLATION_CACHE_PATH)
    translator.translate_batch(texts_to_translate, batch_size=32)

    def get_tr(sid: str) -> dict[str, str]:
        segs = scheme_segments[sid]
        return {k: translator.cache.get(v, "") if v else "" for k, v in segs.items()}

    # Build Marathi training examples across 220 schemes + grounded English examples across 45 schemes
    all_qtypes = ["what_is", "eligibility", "benefits", "documents", "how_to_apply", "unanswerable"]
    train_examples: list[dict[str, Any]] = []
    for s in train_schemes:
        # Take 5 diverse Marathi question types per scheme (always keep unanswerable + 4 others) -> ~1100 Marathi
        chosen_qtypes = ["unanswerable"] + rng.sample(["what_is", "eligibility", "benefits", "documents", "how_to_apply"], 4)
        train_examples.extend(build_qa_for_scheme(s, get_tr(s["id"]), rng, chosen_qtypes))

    # Add 45 * 6 = 270 bilingual grounded English examples (on non-eval schemes) so English queries answer in English
    for s in train_schemes[:45]:
        train_examples.extend(build_english_qa_for_scheme(s, rng, all_qtypes))

    # Optionally include verified Marathi matched QA pairs from qa_pairs.jsonl (rule h)
    verified_qa_added = 0
    if QA_PATH.exists():
        with QA_PATH.open("r", encoding="utf-8") as f:
            for ln in f:
                qrec = json.loads(ln)
                if qrec.get("source_fact_check") != "matched" or qrec.get("language") != "other":
                    continue
                topic_np = dedupe_name_part(qrec.get("topic") or "")
                matched_s = schemes_by_name.get(topic_np)
                if not matched_s or matched_s["id"] in eval_ids or topic_np in eval_names:
                    continue
                # Ensure Devanagari script (Marathi/Hindi) and clean fact check
                if not re.search(r"[\u0900-\u097F]", qrec["question"]):
                    continue
                ctx = format_scheme_context(matched_s)
                citation = _format_citation(matched_s)
                train_examples.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{qrec['question']}\n\n[योजनेचा संदर्भ / Scheme Context]\n{ctx}"},
                        {"role": "assistant", "content": f"{qrec['answer']}\n\n({citation})"},
                    ],
                    "scheme_id": matched_s["id"],
                    "question_type": "verified_qa",
                    "question_mr": qrec["question"],
                    "source": "original",
                    "reviewed_by_human": False,
                    "_key_facts": [],
                    "_scheme_snapshot": matched_s,
                })
                verified_qa_added += 1
                if verified_qa_added >= 20:
                    break

    # Build exactly 100 held-out eval examples across 18 disjoint schemes
    # Guarantee all 18 schemes and balanced question types (5 per scheme = 90, plus 10 more = 100)
    eval_examples: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for s in eval_schemes:
        s_exs = build_qa_for_scheme(s, get_tr(s["id"]), rng, all_qtypes)
        rng.shuffle(s_exs)
        eval_examples.extend(s_exs[:5])
        leftovers.extend(s_exs[5:])
    rng.shuffle(leftovers)
    eval_examples.extend(leftovers[: 100 - len(eval_examples)])
    rng.shuffle(eval_examples)

    # Verify zero overlap between train and eval scheme IDs
    train_sids = {e["scheme_id"] for e in train_examples}
    assert not (train_sids & eval_ids), "Train/Eval scheme overlap detected!"

    # Check numeric grounding across train and eval
    flagged_train = 0
    for ex in train_examples:
        if verify_numbers(ex):
            flagged_train += 1
    flagged_eval = 0
    for ex in eval_examples:
        if verify_numbers(ex):
            flagged_eval += 1

    # Write data/train/train.jsonl (strictly matching M2 schema)
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for ex in train_examples:
            out = {
                "messages": ex["messages"],
                "scheme_id": ex["scheme_id"],
                "source": ex["source"],
                "reviewed_by_human": ex["reviewed_by_human"],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    # Write data/eval/eval.jsonl and data/eval/eval_gold.jsonl
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_PATH.open("w", encoding="utf-8") as fe, EVAL_GOLD_PATH.open("w", encoding="utf-8") as fg:
        for idx, ex in enumerate(eval_examples):
            qid = f"eval-{idx:03d}"
            s = ex["_scheme_snapshot"]
            fe.write(json.dumps({
                "eval_id": qid,
                "scheme_id": ex["scheme_id"],
                "scheme_name": s["name"],
                "question_type": ex["question_type"],
                "question": ex["question_mr"],
                "messages": ex["messages"][:2],  # system + user (no gold answer)
            }, ensure_ascii=False) + "\n")
            fg.write(json.dumps({
                "eval_id": qid,
                "scheme_id": ex["scheme_id"],
                "scheme_name": s["name"],
                "question_type": ex["question_type"],
                "question": ex["question_mr"],
                "gold_answer": ex["messages"][2]["content"],
                "key_facts": ex["_key_facts"],
                "official_url": s.get("official_url"),
                "as_of_date": s.get("last_verified"),
                "is_unanswerable": ex["question_type"] == "unanswerable",
            }, ensure_ascii=False) + "\n")

    # Report counts
    qtype_counts = Counter(e["question_type"] for e in train_examples)
    src_counts = Counter(e["source"] for e in train_examples)
    eval_qtype_counts = Counter(e["question_type"] for e in eval_examples)

    report_lines = [
        "# Training & Evaluation Data Report (`M2`)",
        "",
        "## 1. Resolution of the 113-Scheme Count Issue",
        "",
        "The earlier observation that 4,702 input rows turned into 113 schemes has been **resolved**:",
        "- `data/merged/schemes.jsonl` actually contains **4,536 unique schemes** across 5 scheme sources.",
        "- The number **113** was only the subset of schemes kept *from `indian_government_schemes.csv` (`indian_government_schemes_enriched`)* after deduplication, because 4,682 of its 4,702 rows duplicated schemes already present with fuller details (including `how_to_apply` steps) in `indian-government-schemes-2025` (4,223 kept) and `MyScheme India 4670` (91 kept).",
        "- All URLs from merged duplicates were preserved in `source_urls`, so no schemes were lost.",
        "",
        "## 2. Translation & Unverified QA Policy",
        "",
        f"- **Marathi Translator Used**: `{TRANSLATOR_MODEL}` (`eng_Latn` → `mar_Deva`, offline local NMT; IndicTrans2 was blocked by gated HF access without an `HF_TOKEN`).",
        "- **Unverified QA Handling**: `data/merged/qa_pairs.jsonl` facts are treated as **unverified**. Only QA pairs with `source_fact_check == \"matched\"` against a scheme record were eligible (added " + str(verified_qa_added) + " matched Indic pairs).",
        "",
        "## 3. Dataset Sizes & Breakdowns",
        "",
        f"- **Training examples (`data/train/train.jsonl`)**: **{len(train_examples)}** (from {len(train_schemes)} training schemes)",
        f"- **Held-out eval examples (`data/eval/eval.jsonl`)**: **{len(eval_examples)}** (from **{len(eval_schemes)}** disjoint held-out schemes)",
        f"- **Flagged examples with numbers outside scheme record**: Training = **{flagged_train}**, Eval = **{flagged_eval}**",
        "",
        "### Training Examples by Question Type",
        "",
        "| Question Type | Count |",
        "|---|---:|",
        *[f"| `{k}` | {v} |" for k, v in sorted(qtype_counts.items())],
        "",
        "### Training Examples by Source",
        "",
        "| Source | Count |",
        "|---|---:|",
        *[f"| `{k}` | {v} |" for k, v in sorted(src_counts.items())],
        "",
        "### Held-out Eval Examples by Question Type",
        "",
        "| Question Type | Count |",
        "|---|---:|",
        *[f"| `{k}` | {v} |" for k, v in sorted(eval_qtype_counts.items())],
        "",
        f"## 4. Held-out Scheme IDs ({len(eval_schemes)} schemes, zero overlap with training)",
        "",
        *[f"- `{s['id']}` — {s['name']} (`{s.get('level')}` / `{s.get('state') or 'Central'}`)" for s in eval_schemes],
        "",
    ]
    write_report(DATA_REPORT_PATH, "\n".join(report_lines))
    print(f"Wrote {len(train_examples)} train examples and {len(eval_examples)} eval examples.")
    print(f"Flagged numeric mismatches: train={flagged_train}, eval={flagged_eval}")


if __name__ == "__main__":
    main()
