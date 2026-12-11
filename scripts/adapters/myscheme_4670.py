"""Adapter for data/raw/MyScheme India 4670 Govt Welfare Schemes/."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_qa_record, make_scheme_record, map_category
from utils import (
    extract_urls,
    normalize_date,
    normalize_list,
    slugify,
    strip_html_and_noise,
)

SOURCE_FOLDER = "MyScheme India 4670 Govt Welfare Schemes"
SOURCE_LICENSE = "not stated"
REFERENCE_DATE = "2026-12-10"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "slug", "id", "prefix ms- + slugify", "Prefixed intermediate ID to avoid cross-source collisions"),
    (SOURCE_FOLDER, "scheme_name", "name", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "short_title", "unmapped", "ignored", "Abbreviation not in target schema"),
    (SOURCE_FOLDER, "level", "level", "Central->central; State/State/ UT->state", "Validated against state"),
    (SOURCE_FOLDER, "state", "state", "strip_html_and_noise", "Null when level is central"),
    (SOURCE_FOLDER, "ministry", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "department", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "beneficiary_type", "unmapped", "ignored", "Too coarse for occupation"),
    (SOURCE_FOLDER, "target_beneficiaries", "unmapped", "ignored", "Too coarse for occupation"),
    (SOURCE_FOLDER, "benefit_type", "unmapped", "ignored", "Cash/In Kind/Composite not in target schema"),
    (SOURCE_FOLDER, "categories", "category", "map_category", "Mapped to 10-value target enum"),
    (SOURCE_FOLDER, "sub_categories", "unmapped", "ignored", "Finer granularity than target enum"),
    (SOURCE_FOLDER, "tags", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "brief_description", "summary", "strip_html_and_noise", "Preferred summary; fallback to detailed_description"),
    (SOURCE_FOLDER, "detailed_description", "summary", "fallback if brief_description empty", "Used only when brief_description is missing"),
    (SOURCE_FOLDER, "benefits", "benefits", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "eligibility", "eligibility_text", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "exclusions", "exclusions", "strip_html_and_noise", "Mapped directly to exclusions"),
    (SOURCE_FOLDER, "application_mode", "unmapped", "ignored", "Online/Offline label not in target schema"),
    (SOURCE_FOLDER, "application_process", "how_to_apply", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "documents_required", "documents_required", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "references", "source_urls", "extract_urls", "Added to source_urls"),
    (SOURCE_FOLDER, "scheme_open_date", "review_reasons", "normalize_date check", "Validated ISO date format; flagged if ambiguous"),
    (SOURCE_FOLDER, "scheme_close_date", "status", "normalize_date vs 2026-12-10", "closed if <2026-12-10, active if >=2026-12-10, else unknown"),
    (SOURCE_FOLDER, "dbt_scheme", "unmapped", "ignored", "Boolean flag not in target schema"),
    (SOURCE_FOLDER, "faq_count", "unmapped", "ignored", "Metadata count"),
    (SOURCE_FOLDER, "source_url", "official_url, source_urls", "https validation", "Primary official_url if valid https"),
    # schemes_faqs.csv columns
    (SOURCE_FOLDER, "schemes_faqs.csv:scheme_slug", "id", "prefix msfaq-", "Used in QA ID and scheme linking"),
    (SOURCE_FOLDER, "schemes_faqs.csv:scheme_name", "topic", "strip_html_and_noise", "Used as QA topic and scheme fact-check match"),
    (SOURCE_FOLDER, "schemes_faqs.csv:faq_number", "id", "suffix in qa id", "Ensures unique QA ID"),
    (SOURCE_FOLDER, "schemes_faqs.csv:question", "question", "strip_html_and_noise", "Dropped if <5 words"),
    (SOURCE_FOLDER, "schemes_faqs.csv:answer", "answer", "strip_html_and_noise", "Dropped if <5 words"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "schemes.csv" if path.is_dir() else path
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def load_qa(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "schemes_faqs.csv" if path.is_dir() else path
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def to_scheme(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    slug = slugify(raw.get("slug") or raw_name or "")
    record_id = f"ms-{slug}"

    raw_level = (raw.get("level") or "").strip().lower()
    raw_state = strip_html_and_noise(raw.get("state"), preserve_newlines=False)
    if "central" in raw_level:
        level = "central"
        state = None
    elif "state" in raw_level:
        level = "state"
        state = raw_state
    else:
        level = None
        state = raw_state

    summary = strip_html_and_noise(raw.get("brief_description"), preserve_newlines=True)
    if not summary:
        summary = strip_html_and_noise(raw.get("detailed_description"), preserve_newlines=True)

    benefits = strip_html_and_noise(raw.get("benefits"), preserve_newlines=True)
    eligibility_text = strip_html_and_noise(raw.get("eligibility"), preserve_newlines=True)
    exclusions = strip_html_and_noise(raw.get("exclusions"), preserve_newlines=True)
    how_to_apply = normalize_list(raw.get("application_process"))
    documents_required = normalize_list(raw.get("documents_required"))

    source_url_list = extract_urls(raw.get("source_url"))
    ref_urls = extract_urls(raw.get("references"))
    official_url = source_url_list[0] if source_url_list else None
    source_urls = list(dict.fromkeys(source_url_list + ref_urls))

    extra_reasons: list[str] = []
    _, open_err = normalize_date(raw.get("scheme_open_date"))
    if open_err:
        extra_reasons.append(open_err)

    close_date, close_err = normalize_date(raw.get("scheme_close_date"))
    if close_err:
        extra_reasons.append(close_err)
        status = "unknown"
    elif close_date:
        status = "closed" if close_date < REFERENCE_DATE else "active"
    else:
        status = "unknown"

    return make_scheme_record(
        record_id=record_id,
        name=raw_name,
        level=level,
        state=state,
        category=map_category(raw.get("categories")),
        summary=summary,
        benefits=benefits,
        eligibility_text=eligibility_text,
        exclusions=exclusions,
        documents_required=documents_required,
        how_to_apply=how_to_apply,
        official_url=official_url,
        source_urls=source_urls,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        status=status,
        last_verified=None,
        extra_review_reasons=extra_reasons,
    )


def to_qa(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    s_slug = slugify(raw.get("scheme_slug") or raw.get("scheme_name") or "faq")
    faq_num = (raw.get("faq_number") or "0").strip()
    qa_id = f"msfaq-{s_slug}-{faq_num}"
    scheme_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    return make_qa_record(
        qa_id=qa_id,
        question=raw.get("question"),
        answer=raw.get("answer"),
        topic=scheme_name,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        scheme_name_hint=scheme_name,
    )
