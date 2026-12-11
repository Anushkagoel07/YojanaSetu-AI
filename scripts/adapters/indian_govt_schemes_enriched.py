"""Adapter for data/raw/indian_government_schemes_enriched/."""
from __future__ import annotations

import csv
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

SOURCE_FOLDER = "indian_government_schemes_enriched"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "scheme_id", "id", "prefix igse- + slugify", "Prefixed intermediate ID"),
    (SOURCE_FOLDER, "scheme_name", "name", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "scheme_category", "unmapped", "ignored", "Superseded by scheme_category_clean"),
    (SOURCE_FOLDER, "scheme_category_clean", "category", "map_category", "Mapped to 10-value target enum"),
    (SOURCE_FOLDER, "issuing_authority", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "issuing_authority_normalized", "unmapped", "ignored", "Not in target schema"),
    (SOURCE_FOLDER, "min_age", "eligibility.min_age", "parse int if present", "Explicit non-inferred age only"),
    (SOURCE_FOLDER, "max_age", "eligibility.max_age", "parse int if present", "Explicit non-inferred age only"),
    (SOURCE_FOLDER, "max_annual_income", "eligibility.max_income", "parse int if present", "Explicit non-inferred income only"),
    (SOURCE_FOLDER, "min_age_inferred", "unmapped", "ignored", "Conservative rule: do not use inferred eligibility numbers"),
    (SOURCE_FOLDER, "max_age_inferred", "unmapped", "ignored", "Conservative rule: do not use inferred eligibility numbers"),
    (SOURCE_FOLDER, "income_inferred", "unmapped", "ignored", "Conservative rule: do not use inferred eligibility numbers"),
    (SOURCE_FOLDER, "allowed_occupations", "eligibility.occupation", "normalize_list", "Split semicolon-separated occupations"),
    (SOURCE_FOLDER, "allowed_social_categories", "eligibility.social_category", "normalize_list + uppercase", "Split semicolon-separated categories"),
    (SOURCE_FOLDER, "required_disability_status", "eligibility.other_conditions", "append disability condition", "Added when non-empty"),
    (SOURCE_FOLDER, "state_restricted_to_normalized", "state", "All India->null; else state", "Paired with is_national_scheme"),
    (SOURCE_FOLDER, "gender_restricted_to", "eligibility.gender", "any->all; female/male", "Normalized gender constraint"),
    (SOURCE_FOLDER, "is_national_scheme", "level", "True->central; False->state", "Validated against state"),
    (SOURCE_FOLDER, "eligibility_text_clean", "eligibility_text", "strip_html_and_noise", "Preserved verbatim after cleanup"),
    (SOURCE_FOLDER, "benefit_summary", "summary", "strip_html_and_noise", "Used as summary (and benefits fallback)"),
    (SOURCE_FOLDER, "benefit_value_estimate", "benefits", "strip_html_and_noise", "Fallback to benefit_summary if empty"),
    (SOURCE_FOLDER, "benefit_value_numeric", "unmapped", "ignored", "Keep original benefit text; avoid silent unit conversion"),
    (SOURCE_FOLDER, "benefit_currency", "unmapped", "ignored", "Currency symbol metadata"),
    (SOURCE_FOLDER, "required_documents", "documents_required", "normalize_list", "Split on semicolons"),
    (SOURCE_FOLDER, "application_url", "source_urls", "extract_urls", "Added to source_urls"),
    (SOURCE_FOLDER, "official_source_url", "official_url, source_urls", "https validation", "Primary official_url if valid https"),
    (SOURCE_FOLDER, "last_verified_date", "last_verified", "normalize_date", "ISO YYYY-MM-DD"),
    (SOURCE_FOLDER, "eligibility_verified", "unmapped", "ignored", "Source verification flag"),
    (SOURCE_FOLDER, "data_quality_score", "unmapped", "ignored", "Source quality score"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "indian_government_schemes.csv" if path.is_dir() else path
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
    raw_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    slug = slugify(raw.get("scheme_id") or raw_name or "")
    record_id = f"igse-{slug}"

    is_nat = str(raw.get("is_national_scheme") or "").strip().lower() == "true"
    raw_state = strip_html_and_noise(raw.get("state_restricted_to_normalized"), preserve_newlines=False)
    if is_nat or (raw_state and raw_state.lower() in {"all india", "central", "pan india"}):
        level = "central"
        state = None
    elif raw_state:
        level = "state"
        state = raw_state
    else:
        level = None
        state = None

    summary = strip_html_and_noise(raw.get("benefit_summary"), preserve_newlines=True)
    benefits = strip_html_and_noise(raw.get("benefit_value_estimate"), preserve_newlines=True) or summary
    eligibility_text = strip_html_and_noise(raw.get("eligibility_text_clean"), preserve_newlines=True)
    documents_required = normalize_list(raw.get("required_documents"))

    official_urls = extract_urls(raw.get("official_source_url"))
    apply_urls = extract_urls(raw.get("application_url"))
    official_url = official_urls[0] if official_urls else None
    source_urls = list(dict.fromkeys(official_urls + apply_urls))

    min_age = _parse_num(raw.get("min_age"))
    max_age = _parse_num(raw.get("max_age"))
    max_income = _parse_num(raw.get("max_annual_income"))

    raw_gender = (raw.get("gender_restricted_to") or "").strip().lower()
    if raw_gender == "any":
        gender: str | None = "all"
    elif raw_gender in {"male", "female", "all"}:
        gender = raw_gender
    else:
        gender = None

    occupation = normalize_list(raw.get("allowed_occupations"))
    raw_cats = normalize_list(raw.get("allowed_social_categories"))
    social_category = [
        c.upper() if c.lower() in {"sc", "st", "obc", "ews"} else c.title()
        for c in raw_cats
    ]

    other_conditions: list[str] = []
    disab = strip_html_and_noise(raw.get("required_disability_status"), preserve_newlines=False)
    if disab:
        other_conditions.append(f"disability: {disab}")

    extra_reasons: list[str] = []
    last_verified, date_err = normalize_date(raw.get("last_verified_date"))
    if date_err:
        extra_reasons.append(date_err)

    return make_scheme_record(
        record_id=record_id,
        name=raw_name,
        level=level,
        state=state,
        category=map_category(raw.get("scheme_category_clean") or raw.get("scheme_category")),
        summary=summary,
        benefits=benefits,
        eligibility_text=eligibility_text,
        occupation=occupation,
        gender=gender,
        min_age=min_age,
        max_age=max_age,
        max_income=max_income,
        social_category=social_category,
        other_conditions=other_conditions,
        exclusions=None,
        documents_required=documents_required,
        how_to_apply=[],
        official_url=official_url,
        source_urls=source_urls,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        status="unknown",
        last_verified=last_verified,
        extra_review_reasons=extra_reasons,
    )
