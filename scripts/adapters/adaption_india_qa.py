"""Adapter for data/raw/adaption-india-govt-schemes-qa/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_qa_record
from utils import strip_html_and_noise

SOURCE_FOLDER = "adaption-india-govt-schemes-qa"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "scheme_name", "topic", "strip_html_and_noise", "Used as topic and scheme matching hint"),
    (SOURCE_FOLDER, "benefit", "unmapped", "ignored", "Short summary bullet already embedded in enhanced_prompt"),
    (SOURCE_FOLDER, "enhanced_prompt", "question", "strip_html_and_noise", "Prompt/question text"),
    (SOURCE_FOLDER, "enhanced_completion", "answer", "strip_html_and_noise", "Completion/answer text"),
    (SOURCE_FOLDER, "category", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "eligibility", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "how_to_apply", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "official_link", "official_url_hint", "used for scheme matching", "Used internally for Phase 6 fact-checking"),
    (SOURCE_FOLDER, "state", "unmapped", "ignored", "Not in target QA schema"),
]


def load(path: Path) -> Iterable[dict[str, Any]]:
    jsonl_path = path / "data" / "train_0.jsonl" if path.is_dir() else path
    with jsonl_path.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            obj["_row_idx"] = idx
            yield obj


def to_qa(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    idx = raw.get("_row_idx", 0)
    qa_id = f"adaptindia-{idx}"
    scheme_name = strip_html_and_noise(raw.get("scheme_name"), preserve_newlines=False)
    official_link = strip_html_and_noise(raw.get("official_link"), preserve_newlines=False)
    return make_qa_record(
        qa_id=qa_id,
        question=raw.get("enhanced_prompt"),
        answer=raw.get("enhanced_completion"),
        topic=scheme_name or raw.get("category"),
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        scheme_name_hint=scheme_name,
        official_url_hint=official_link,
    )
