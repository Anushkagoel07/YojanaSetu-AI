"""Adapter for data/raw/updated_data/."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_scheme_record, map_category
from utils import normalize_list, slugify, strip_html_and_noise

SOURCE_FOLDER = "updated_data"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "scheme_name", "name", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "slug", "id", "prefix ud- + slugify", "Prefixed intermediate ID to avoid cross-source collisions"),
    (SOURCE_FOLDER, "details", "summary", "strip_html_and_noise", "Required; record dropped if empty"),
    (SOURCE_FOLDER, "benefits", "benefits", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "eligibility", "eligibility_text", "strip_html_and_noise", "Preserved verbatim after HTML/noise cleanup"),
    (SOURCE_FOLDER, "application", "how_to_apply", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "documents", "documents_required", "normalize_list", "Split on newlines/semicolons/bullets"),
    (SOURCE_FOLDER, "level", "level", "Central->central; State->null (missing state)", "No state column in source; State rows set level=null and flagged"),
    (SOURCE_FOLDER, "schemeCategory", "category", "map_category", "Mapped to 10-value target enum"),
    (SOURCE_FOLDER, "", "unmapped", "ignored", "Unnamed empty column in CSV"),
    (SOURCE_FOLDER, "tags", "unmapped", "ignored", "Not in target schema"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = path / "updated_data.csv" if path.is_dir() else path
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def to_scheme(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    slug = slugify(raw.get("slug") or raw_name or "")
    record_id = f"ud-{slug}"

    raw_level = (raw.get("level") or "").strip().lower()
    if raw_level == "central":
        level: str | None = "central"
    elif raw_level == "state":
        # Source has no state column; make_scheme_record will set level=None and flag state_level_missing_state
        level = "state"
    else:
        level = None

    summary = strip_html_and_noise(raw.get("details"), preserve_newlines=True)
    benefits = strip_html_and_noise(raw.get("benefits"), preserve_newlines=True)
    eligibility_text = strip_html_and_noise(raw.get("eligibility"), preserve_newlines=True)
    how_to_apply = normalize_list(raw.get("application"))
    documents_required = normalize_list(raw.get("documents"))

    return make_scheme_record(
        record_id=record_id,
        name=raw_name,
        level=level,
        state=None,
        category=map_category(raw.get("schemeCategory")),
        summary=summary,
        benefits=benefits,
        eligibility_text=eligibility_text,
        documents_required=documents_required,
        how_to_apply=how_to_apply,
        official_url=None,
        source_urls=[],
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        status="unknown",
        last_verified=None,
    )
