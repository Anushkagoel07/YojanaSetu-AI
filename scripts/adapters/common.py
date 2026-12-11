"""Shared schema constructors and category mapping for per-source adapters."""
from __future__ import annotations

import re
from typing import Any

from utils import (
    detect_language_tag,
    is_filler_document,
    is_placeholder,
    is_valid_https_url,
    strip_html_and_noise,
)

# Priority order from most specific to broadest welfare category
CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Women & Child", ("women and child", "women", "child", "maternal", "girl")),
    ("Health", ("health", "wellness", "medical", "nutrition", "sanitation")),
    ("Education", ("education", "learning", "scholarship", "student", "school")),
    ("Housing", ("housing", "shelter", "awas", "home")),
    ("Agriculture", ("agriculture", "rural", "environment", "farmer", "fisheries", "animal husbandry", "kisan")),
    ("Skill Development", ("skill", "training", "vocational", "apprenticeship")),
    ("Employment", ("employment", "business", "entrepreneurship", "labour", "labor", "msme", "industry", "livelihood")),
    ("Finance", ("banking", "financial", "insurance", "pension", "credit", "loan", "subsidy", "finance")),
    ("Social Security", ("social welfare", "empowerment", "social security", "disability", "senior citizen", "tribal", "minority")),
]

VALID_CATEGORIES = {
    "Agriculture",
    "Health",
    "Housing",
    "Education",
    "Women & Child",
    "Social Security",
    "Employment",
    "Skill Development",
    "Finance",
    "Other",
}


def map_category(raw_cat: Any) -> str | None:
    if is_placeholder(raw_cat):
        return None
    text = str(raw_cat).lower()
    for target, keywords in CATEGORY_RULES:
        if any(kw in text for kw in keywords):
            return target
    return "Other"


def word_count(text: str | None) -> int:
    if not text:
        return 0
    return len(re.findall(r"\S+", text))


def make_scheme_record(
    *,
    record_id: str,
    name: str | None,
    level: str | None,
    state: str | None,
    category: str | None,
    summary: str | None,
    benefits: str | None,
    eligibility_text: str | None,
    occupation: list[str] | None = None,
    gender: str | None = None,
    min_age: int | None = None,
    max_age: int | None = None,
    max_income: int | float | None = None,
    social_category: list[str] | None = None,
    other_conditions: list[str] | None = None,
    exclusions: str | None = None,
    documents_required: list[str] | None = None,
    how_to_apply: list[str] | None = None,
    official_url: str | None = None,
    source_urls: list[str] | None = None,
    source_dataset: str,
    source_license: str,
    status: str = "unknown",
    last_verified: str | None = None,
    extra_review_reasons: list[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate required fields, compute needs_review flags, and return target scheme dict."""
    name = strip_html_and_noise(name, preserve_newlines=False, normalize_quotes=True)
    summary = strip_html_and_noise(summary, preserve_newlines=False, normalize_quotes=True)
    benefits = strip_html_and_noise(benefits, preserve_newlines=False, normalize_quotes=True)
    eligibility_text = strip_html_and_noise(eligibility_text, preserve_newlines=False, normalize_quotes=True)
    exclusions = strip_html_and_noise(exclusions, preserve_newlines=False, normalize_quotes=True)
    state = strip_html_and_noise(state, preserve_newlines=False, normalize_quotes=True)

    clean_docs = []
    for doc in (documents_required or []):
        c = strip_html_and_noise(doc, preserve_newlines=False, normalize_quotes=True)
        if c and not is_filler_document(c) and c not in clean_docs:
            clean_docs.append(c)

    clean_apply = []
    for step in (how_to_apply or []):
        c = strip_html_and_noise(step, preserve_newlines=False, normalize_quotes=True)
        if c and c not in clean_apply:
            clean_apply.append(c)

    documents_required = clean_docs
    how_to_apply = clean_apply

    if not name:
        return None, "missing_name"
    if not summary:
        return None, "missing_summary"

    # Enforce strict https URL rule for official_url
    clean_official_url = official_url.strip() if official_url else None
    all_source_urls = list(dict.fromkeys(u for u in (source_urls or []) if u))
    if clean_official_url and not is_valid_https_url(clean_official_url):
        if clean_official_url not in all_source_urls:
            all_source_urls.insert(0, clean_official_url)
        clean_official_url = None
    elif clean_official_url and clean_official_url not in all_source_urls:
        all_source_urls.insert(0, clean_official_url)

    # Validate min_age <= max_age
    review_reasons: list[str] = list(extra_review_reasons or [])
    if min_age is not None and max_age is not None and min_age > max_age:
        review_reasons.append(f"invalid_age_range:{min_age}>{max_age}")
        min_age = None
        max_age = None

    # Validate level = state implies state is non-null
    if level == "state" and not state:
        level = None
        review_reasons.append("state_level_missing_state")

    if not clean_official_url:
        review_reasons.append("missing_official_url")
    if not eligibility_text:
        review_reasons.append("missing_eligibility_text")
    if not benefits:
        review_reasons.append("missing_benefits")
    if status in ("closed", "unknown"):
        review_reasons.append(f"status_{status}")
    if word_count(summary) < 20:
        review_reasons.append("summary_under_20_words")

    # Deduplicate review_reasons preserving order
    review_reasons = list(dict.fromkeys(review_reasons))

    combined_text = " ".join(x for x in [name, summary, benefits or "", eligibility_text or ""] if x)
    lang = detect_language_tag(combined_text)

    if category is not None and category not in VALID_CATEGORIES:
        category = "Other"

    record = {
        "id": record_id,
        "name": name,
        "level": level,
        "state": state,
        "category": category,
        "summary": summary,
        "benefits": benefits,
        "eligibility_text": eligibility_text,
        "eligibility": {
            "occupation": occupation or [],
            "gender": gender,
            "min_age": min_age,
            "max_age": max_age,
            "max_income": max_income,
            "social_category": social_category or [],
            "other_conditions": other_conditions or [],
        },
        "exclusions": exclusions,
        "documents_required": documents_required or [],
        "how_to_apply": how_to_apply or [],
        "official_url": clean_official_url,
        "source_urls": all_source_urls,
        "source_dataset": source_dataset,
        "source_license": source_license or "not stated",
        "status": status,
        "last_verified": last_verified,
        "language": lang,
        "needs_review": len(review_reasons) > 0,
        "review_reasons": review_reasons,
    }
    return record, None


def make_qa_record(
    *,
    qa_id: str,
    question: Any,
    answer: Any,
    topic: Any,
    source_dataset: str,
    source_license: str,
    scheme_name_hint: str | None = None,
    official_url_hint: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Clean HTML, drop invalid/short QA pairs (<5 words), and construct Phase 6 QA record."""
    q_clean = strip_html_and_noise(question, preserve_newlines=False, normalize_quotes=False)
    a_clean = strip_html_and_noise(answer, preserve_newlines=False, normalize_quotes=False)
    if not q_clean:
        return None, "empty_question"
    if not a_clean:
        return None, "empty_answer"
    if word_count(q_clean) < 5:
        return None, "question_under_5_words"
    if word_count(a_clean) < 5:
        return None, "answer_under_5_words"

    topic_clean = strip_html_and_noise(topic, preserve_newlines=False)
    lang = detect_language_tag(f"{q_clean} {a_clean}")

    rec = {
        "id": qa_id,
        "question": q_clean,
        "answer": a_clean,
        "language": lang,
        "topic": topic_clean,
        "source_dataset": source_dataset,
        "source_license": source_license or "not stated",
        "source_fact_check": "not_checked",
        "needs_review": False,
        "review_reasons": [],
    }
    if scheme_name_hint:
        rec["_scheme_name_hint"] = scheme_name_hint
    if official_url_hint:
        rec["_official_url_hint"] = official_url_hint
    return rec, None
