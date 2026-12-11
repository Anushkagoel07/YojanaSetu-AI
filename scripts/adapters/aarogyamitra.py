"""Adapter for data/raw/AarogyaMitra -Rural Healthcare & AI Knowledge Base/."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_scheme_record, map_category
from utils import (
    extract_urls,
    is_valid_https_url,
    normalize_list,
    slugify,
    strip_html_and_noise,
)

SOURCE_FOLDER = "AarogyaMitra -Rural Healthcare & AI Knowledge Base"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "slug", "id", "prefix am- + slugify", "Prefixed intermediate ID to avoid cross-source collisions"),
    (SOURCE_FOLDER, "scheme_id", "unmapped", "ignored", "Internal Mongo/DB hex ID"),
    (SOURCE_FOLDER, "scheme_name", "name", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "short_title", "unmapped", "ignored", "Abbreviation not in target schema"),
    (SOURCE_FOLDER, "state", "state", "Pan India->null; else state", "Paired with level"),
    (SOURCE_FOLDER, "department", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "level", "level", "Central->central; State/State/ UT->state", "Validated against state"),
    (SOURCE_FOLDER, "categories", "category", "map_category", "Mapped to 10-value target enum"),
    (SOURCE_FOLDER, "subcategories", "unmapped", "ignored", "Finer granularity than target enum"),
    (SOURCE_FOLDER, "tags", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "target_beneficiaries", "unmapped", "ignored", "Too coarse for occupation"),
    (SOURCE_FOLDER, "brief_description", "summary", "strip_html_and_noise", "Preferred summary; fallback to description"),
    (SOURCE_FOLDER, "description", "summary", "fallback if brief_description empty", "Used only when brief_description is missing"),
    (SOURCE_FOLDER, "benefits", "benefits", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "eligibility_criteria", "eligibility_text", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "application_process", "how_to_apply", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "documents", "documents_required", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "source_url", "official_url, source_urls", "extract_urls + https check", "First valid https URL -> official_url; all URLs -> source_urls"),
    (SOURCE_FOLDER, "faqs", "unmapped", "ignored", "Unparsed FAQ blob; official FAQs sourced from MyScheme schemes_faqs.csv"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "structured_govt_schemes_converted.csv" if path.is_dir() else path
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def to_scheme(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    slug = slugify(raw.get("slug") or raw_name or "")
    record_id = f"am-{slug}"

    raw_level = (raw.get("level") or "").strip().lower()
    raw_state = strip_html_and_noise(raw.get("state"), preserve_newlines=False)
    if raw_state and raw_state.lower() in {"pan india", "central", "all india"}:
        raw_state = None

    if "central" in raw_level or (not raw_state and not raw_level):
        level = "central" if "central" in raw_level else None
        state = None
    elif "state" in raw_level:
        level = "state"
        state = raw_state
    else:
        level = None
        state = raw_state

    summary = strip_html_and_noise(raw.get("brief_description"), preserve_newlines=True)
    if not summary:
        summary = strip_html_and_noise(raw.get("description"), preserve_newlines=True)

    benefits = strip_html_and_noise(raw.get("benefits"), preserve_newlines=True)
    eligibility_text = strip_html_and_noise(raw.get("eligibility_criteria"), preserve_newlines=True)
    how_to_apply = normalize_list(raw.get("application_process"))
    documents_required = normalize_list(raw.get("documents"))

    urls = extract_urls(raw.get("source_url"))
    https_urls = [u for u in urls if is_valid_https_url(u)]
    official_url = https_urls[0] if https_urls else None

    return make_scheme_record(
        record_id=record_id,
        name=raw_name,
        level=level,
        state=state,
        category=map_category(raw.get("categories")),
        summary=summary,
        benefits=benefits,
        eligibility_text=eligibility_text,
        documents_required=documents_required,
        how_to_apply=how_to_apply,
        official_url=official_url,
        source_urls=urls,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        status="unknown",
        last_verified=None,
    )
