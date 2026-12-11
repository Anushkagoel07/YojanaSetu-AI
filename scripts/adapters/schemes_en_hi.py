"""Adapter for data/raw/indian government schemes dataset english & hindi/."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_qa_record
from utils import strip_html_and_noise

SOURCE_FOLDER = "indian government schemes dataset english & hindi"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "", "id", "row index", "Unnamed CSV index column used in QA ID"),
    (SOURCE_FOLDER, "question", "question", "strip_html_and_noise", "Hindi question variant"),
    (SOURCE_FOLDER, "question_english", "question", "strip_html_and_noise", "English question variant"),
    (SOURCE_FOLDER, "answer", "answer", "strip_html_and_noise", "Hindi answer variant"),
    (SOURCE_FOLDER, "answer_english", "answer", "strip_html_and_noise", "English answer variant"),
    (SOURCE_FOLDER, "category", "unmapped", "ignored", "Scheme topic used instead of broad category"),
    (SOURCE_FOLDER, "difficulty_level", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "launched_year", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "official_website", "official_url_hint", "used for scheme matching", "Used internally for Phase 6 fact-checking"),
    (SOURCE_FOLDER, "scheme_name", "topic", "strip_html_and_noise", "Used as QA topic and scheme matching hint"),
    (SOURCE_FOLDER, "state_or_central", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "target_beneficiary", "unmapped", "ignored", "Not in target QA schema"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    csv_path = (
        path / "indian government schemes dataset english and hindi.csv"
        if path.is_dir()
        else path
    )
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            row_id = (row.get("") or str(idx)).strip()
            r_hi = dict(row)
            r_hi["_variant"] = "hi"
            r_hi["_row_id"] = row_id
            yield r_hi
            r_en = dict(row)
            r_en["_variant"] = "en"
            r_en["_row_id"] = row_id
            yield r_en


def to_qa(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    variant = raw.get("_variant", "hi")
    row_id = raw.get("_row_id", "0")
    qa_id = f"enhi-{row_id}-{variant}"
    if variant == "en":
        q = raw.get("question_english")
        a = raw.get("answer_english")
    else:
        q = raw.get("question")
        a = raw.get("answer")

    scheme_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    official_site = strip_html_and_noise(raw.get("official_website"), preserve_newlines=False)
    return make_qa_record(
        qa_id=qa_id,
        question=q,
        answer=a,
        topic=scheme_name or raw.get("category"),
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        scheme_name_hint=scheme_name,
        official_url_hint=official_site,
    )
