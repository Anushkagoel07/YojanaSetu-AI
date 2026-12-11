"""Adapter for data/raw/indian-government-schemes-2025/."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_scheme_record, map_category
from utils import (
    extract_urls,
    is_placeholder,
    normalize_date,
    normalize_list,
    slugify,
    strip_html_and_noise,
)

SOURCE_FOLDER = "indian-government-schemes-2025"
SOURCE_LICENSE = "cc-by-4.0"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "slug", "id", "prefix s25- + slugify", "Prefixed intermediate ID to avoid cross-source collisions"),
    (SOURCE_FOLDER, "name", "name", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "description", "summary", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "ministry", "unmapped", "ignored", "Not in target schema; Central/State inferred from state column"),
    (SOURCE_FOLDER, "department", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "state", "level, state", "Central->level=central,state=null; else level=state", "Clean state name"),
    (SOURCE_FOLDER, "category", "category", "map_category", "Mapped to 10-value target enum"),
    (SOURCE_FOLDER, "beneficiary_type", "unmapped", "ignored", "Too coarse (Individual/Infra/Family) for occupation"),
    (SOURCE_FOLDER, "benefits", "benefits", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "eligibility_text", "eligibility_text", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "application_process", "how_to_apply", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "documents_required", "documents_required", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "apply_url", "source_urls", "extract_urls", "Added to source_urls"),
    (SOURCE_FOLDER, "official_url", "official_url, source_urls", "https validation", "Primary official_url if valid https"),
    (SOURCE_FOLDER, "eligibility_age_min", "eligibility.min_age", "parse int if not null", "Literal 'null' mapped to null"),
    (SOURCE_FOLDER, "eligibility_age_max", "eligibility.max_age", "parse int if not null", "Literal 'null' mapped to null"),
    (SOURCE_FOLDER, "eligibility_gender", "eligibility.gender", "lowercase if valid", "female/male/all or null"),
    (SOURCE_FOLDER, "eligibility_caste", "eligibility.social_category", "json.loads list", "Parsed JSON array of categories"),
    (SOURCE_FOLDER, "eligibility_income_max", "eligibility.max_income", "parse int/float if not null", "Literal 'null' mapped to null"),
    (SOURCE_FOLDER, "eligibility_residence", "eligibility.other_conditions", "append if rural/urban", "Skipped when 'both' or null"),
    (SOURCE_FOLDER, "eligibility_state", "unmapped", "ignored", "Redundant with state column"),
    (SOURCE_FOLDER, "eligibility_disability", "eligibility.other_conditions", "append if true", "Adds 'Persons with Disability'"),
    (SOURCE_FOLDER, "eligibility_bpl", "eligibility.other_conditions", "append if true", "Adds 'BPL'"),
    (SOURCE_FOLDER, "scraped_at", "last_verified", "normalize_date", "ISO YYYY-MM-DD from scrape timestamp"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "Schemes.csv" if path.is_dir() else path
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def _parse_num(val: Any) -> int | None:
    if is_placeholder(val):
        return None
    try:
        fval = float(str(val).strip())
        return int(fval) if fval.is_integer() else int(round(fval))
    except ValueError:
        return None


def to_scheme(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw_name = strip_html_and_noise(raw.get("name"), preserve_newlines=False)
    slug = slugify(raw.get("slug") or raw_name or "")
    record_id = f"s25-{slug}"

    raw_state = strip_html_and_noise(raw.get("state"), preserve_newlines=False)
    if raw_state and raw_state.lower() == "central":
        level = "central"
        state = None
    elif raw_state:
        level = "state"
        state = raw_state
    else:
        level = None
        state = None

    summary = strip_html_and_noise(raw.get("description"), preserve_newlines=True)
    benefits = strip_html_and_noise(raw.get("benefits"), preserve_newlines=True)
    eligibility_text = strip_html_and_noise(raw.get("eligibility_text"), preserve_newlines=True)
    how_to_apply = normalize_list(raw.get("application_process"))
    documents_required = normalize_list(raw.get("documents_required"))

    official_urls = extract_urls(raw.get("official_url"))
    apply_urls = extract_urls(raw.get("apply_url"))
    official_url = official_urls[0] if official_urls else None
    source_urls = list(dict.fromkeys(official_urls + apply_urls))

    min_age = _parse_num(raw.get("eligibility_age_min"))
    max_age = _parse_num(raw.get("eligibility_age_max"))
    max_income = _parse_num(raw.get("eligibility_income_max"))

    raw_gender = strip_html_and_noise(raw.get("eligibility_gender"), preserve_newlines=False)
    gender = raw_gender.lower() if raw_gender and raw_gender.lower() in {"male", "female", "all"} else None

    social_category: list[str] = []
    raw_caste = raw.get("eligibility_caste")
    if not is_placeholder(raw_caste):
        try:
            parsed_caste = json.loads(str(raw_caste))
            if isinstance(parsed_caste, list):
                social_category = [str(c).strip() for c in parsed_caste if str(c).strip()]
        except json.JSONDecodeError:
            social_category = normalize_list(raw_caste)

    other_conditions: list[str] = []
    res = strip_html_and_noise(raw.get("eligibility_residence"), preserve_newlines=False)
    if res and res.lower() in {"rural", "urban"}:
        other_conditions.append(f"residence: {res.lower()}")
    if str(raw.get("eligibility_disability") or "").strip().lower() == "true":
        other_conditions.append("Persons with Disability")
    if str(raw.get("eligibility_bpl") or "").strip().lower() == "true":
        other_conditions.append("BPL")

    extra_reasons: list[str] = []
    last_verified, date_err = normalize_date(raw.get("scraped_at"))
    if date_err:
        extra_reasons.append(date_err)

    return make_scheme_record(
        record_id=record_id,
        name=raw_name,
        level=level,
        state=state,
        category=map_category(raw.get("category")),
        summary=summary,
        benefits=benefits,
        eligibility_text=eligibility_text,
        occupation=[],
        gender=gender,
        min_age=min_age,
        max_age=max_age,
        max_income=max_income,
        social_category=social_category,
        other_conditions=other_conditions,
        exclusions=None,
        documents_required=documents_required,
        how_to_apply=how_to_apply,
        official_url=official_url,
        source_urls=source_urls,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        status="unknown",
        last_verified=last_verified,
        extra_review_reasons=extra_reasons,
    )
