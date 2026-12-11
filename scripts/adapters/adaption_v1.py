"""Adapter for data/raw/adaption-government-schemes-v1/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from adapters.common import make_qa_record
from utils import strip_html_and_noise

SOURCE_FOLDER = "adaption-government-schemes-v1"
SOURCE_LICENSE = "not stated"

FIELD_MAPPING: list[tuple[str, str, str, str, str]] = [
    (SOURCE_FOLDER, "user_query", "question", "strip_html_and_noise", "Citizen query preserved verbatim after cleanup"),
    (SOURCE_FOLDER, "combined_completition", "answer", "strip_html_and_noise", "Primary resolution text; fallback to enhanced_completion"),
    (SOURCE_FOLDER, "enhanced_prompt", "unmapped", "ignored", "Prompt wrapper around user_query"),
    (SOURCE_FOLDER, "enhanced_completion", "answer", "fallback if combined_completition empty", "Used only when combined_completition is empty"),
    (SOURCE_FOLDER, "actions_suggestions_next_step", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "answer_guidance", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "domain_category", "topic", "fallback if subdomain empty", "Used when subdomain is missing"),
    (SOURCE_FOLDER, "feedback", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "learning_outcome", "unmapped", "ignored", "Not in target QA schema"),
    (SOURCE_FOLDER, "source", "unmapped", "ignored", "Metadata"),
    (SOURCE_FOLDER, "subdomain", "topic", "strip_html_and_noise", "Primary topic label"),
    (SOURCE_FOLDER, "userprofile", "unmapped", "ignored", "Not in target QA schema"),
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
    qa_id = f"adaptv1-{idx}"
    q = raw.get("user_query")
    a = raw.get("combined_completition") or raw.get("enhanced_completion")
    topic = raw.get("subdomain") or raw.get("domain_category")
    return make_qa_record(
        qa_id=qa_id,
        question=q,
        answer=a,
        topic=topic,
        source_dataset=SOURCE_FOLDER,
        source_license=SOURCE_LICENSE,
        scheme_name_hint=strip_html_and_noise(raw.get("subdomain"), preserve_newlines=False),
    )
