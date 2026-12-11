"""End-to-end reproducible dataset build pipeline (Phases 1-9).

Run from workspace root:
    python scripts/build_dataset.py
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure scripts/ is on sys.path so relative imports work from any cwd
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from adapters import (
    aarogyamitra,
    adaption_india_qa,
    adaption_v1,
    indian_govt_schemes_2025,
    indian_govt_schemes_enriched,
    myscheme_4670,
    schemes_en_hi,
    updated_data,
)
from inspect_raw import generate_inspection_reports
from utils import (
    REPORTS_DIR,
    ROOT,
    dedupe_key,
    dedupe_name_part,
    is_valid_https_url,
    url_match_key,
    write_report,
)

RAW_DIR = ROOT / "data" / "raw"
PARSED_DIR = ROOT / "data" / "parsed"
MERGED_DIR = ROOT / "data" / "merged"

REQUIRED_SCHEME_FIELDS: dict[str, tuple[type, ...]] = {
    "id": (str,),
    "name": (str,),
    "level": (str, type(None)),
    "state": (str, type(None)),
    "category": (str, type(None)),
    "summary": (str,),
    "benefits": (str, type(None)),
    "eligibility_text": (str, type(None)),
    "eligibility": (dict,),
    "exclusions": (str, type(None)),
    "documents_required": (list,),
    "how_to_apply": (list,),
    "official_url": (str, type(None)),
    "source_urls": (list,),
    "source_dataset": (str,),
    "source_license": (str,),
    "status": (str,),
    "last_verified": (str, type(None)),
    "language": (str,),
    "needs_review": (bool,),
    "review_reasons": (list,),
}

REQUIRED_ELIGIBILITY_FIELDS: dict[str, tuple[type, ...]] = {
    "occupation": (list,),
    "gender": (str, type(None)),
    "min_age": (int, type(None)),
    "max_age": (int, type(None)),
    "max_income": (int, float, type(None)),
    "social_category": (list,),
    "other_conditions": (list,),
}

SOURCE_PRIORITY = {
    "indian-government-schemes-2025": 5,
    "MyScheme India 4670 Govt Welfare Schemes": 4,
    "AarogyaMitra -Rural Healthcare & AI Knowledge Base": 3,
    "indian_government_schemes_enriched": 2,
    "updated_data": 1,
}

HTML_CHECK_RE = re.compile(r"<[a-zA-Z][^>]*>")
INDIC_DIGIT_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")
HIGH_TRAFFIC_KEYWORDS = (
    "kisan",
    "ayushman",
    "awas",
    "mudra",
    "matru vandana",
    "atal pension",
    "jan dhan",
    "mgnrega",
    "fasal bima",
    "ujjwala",
    "sukanya",
    "vishwakarma",
    "svanidhi",
    "saubhagya",
    "scholarship",
)


def _count_non_null_fields(rec: dict[str, Any]) -> int:
    score = 0
    for k, v in rec.items():
        if k in {"id", "needs_review", "review_reasons"}:
            continue
        if k == "eligibility" and isinstance(v, dict):
            for ek, ev in v.items():
                if isinstance(ev, list):
                    if ev:
                        score += 1
                elif ev is not None:
                    score += 1
        elif isinstance(v, list):
            if v:
                score += 1
        elif v is not None and v != "":
            score += 1
    return score


def _clean_parsed_dir() -> None:
    if PARSED_DIR.exists():
        shutil.rmtree(PARSED_DIR)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)


def run_scheme_adapters(
    timestamp: str,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Counter[str]], list[tuple[str, str, str, str, str]]]:
    """Run Phase 3 & 4 adapters for all rag_schemes sources and write data/parsed/<id>.json."""
    _clean_parsed_dir()
    adapters = [
        (indian_govt_schemes_2025, RAW_DIR / "indian-government-schemes-2025"),
        (myscheme_4670, RAW_DIR / "MyScheme India 4670 Govt Welfare Schemes"),
        (aarogyamitra, RAW_DIR / "AarogyaMitra -Rural Healthcare & AI Knowledge Base"),
        (indian_govt_schemes_enriched, RAW_DIR / "indian_government_schemes_enriched"),
        (updated_data, RAW_DIR / "updated_data"),
    ]

    parsed_records: list[dict[str, Any]] = []
    input_counts: dict[str, int] = {}
    drop_counts: dict[str, Counter[str]] = {}
    field_mappings: list[tuple[str, str, str, str, str]] = []
    seen_ids: set[str] = set()

    for mod, folder_path in adapters:
        src = mod.SOURCE_FOLDER
        field_mappings.extend(mod.FIELD_MAPPING)
        in_cnt = 0
        drops: Counter[str] = Counter()
        for raw in mod.load(folder_path):
            in_cnt += 1
            rec, drop_reason = mod.to_scheme(raw)
            if rec is None:
                drops[drop_reason or "unknown_drop"] += 1
                continue
            # Ensure unique ID in data/parsed/
            base_id = rec["id"]
            uid = base_id
            suffix = 2
            while uid in seen_ids:
                uid = f"{base_id}-{suffix}"
                suffix += 1
            rec["id"] = uid
            seen_ids.add(uid)
            (PARSED_DIR / f"{uid}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            parsed_records.append(rec)
        input_counts[src] = in_cnt
        drop_counts[src] = drops

    return parsed_records, input_counts, drop_counts, field_mappings


def deduplicate_schemes(
    records: list[dict[str, Any]],
    timestamp: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Phase 5: Deduplicate schemes by name+level+state and official_url domain+path."""
    # Union-find over record indices
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def level_state_compatible(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
        l1, s1 = r1.get("level"), r1.get("state")
        l2, s2 = r2.get("level"), r2.get("state")
        if l1 and l2 and l1 != l2:
            return False
        s1_norm = (s1 or "").strip().lower()
        s2_norm = (s2 or "").strip().lower()
        if s1_norm and s2_norm and s1_norm != s2_norm:
            return False
        return True

    def name_tokens_similar(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
        t1 = set(dedupe_name_part(r1["name"]).split())
        t2 = set(dedupe_name_part(r2["name"]).split())
        if not t1 or not t2:
            return False
        jaccard = len(t1 & t2) / len(t1 | t2)
        return jaccard >= 0.5

    by_dkey: dict[str, list[int]] = defaultdict(list)
    by_ukey: dict[str, list[int]] = defaultdict(list)
    merge_reasons: dict[tuple[int, int], str] = {}

    for idx, rec in enumerate(records):
        dk = dedupe_key(rec["name"], rec.get("level"), rec.get("state"))
        if dedupe_name_part(rec["name"]):
            by_dkey[dk].append(idx)
        uk = url_match_key(rec.get("official_url"))
        if uk:
            by_ukey[uk].append(idx)

    for dk, idxs in by_dkey.items():
        if len(idxs) > 1:
            anchor = idxs[0]
            for other in idxs[1:]:
                if level_state_compatible(records[anchor], records[other]):
                    union(anchor, other)
                    merge_reasons[(anchor, other)] = f"name_level_state:{dk}"

    for uk, idxs in by_ukey.items():
        if len(idxs) > 1:
            is_unique_scheme_url = uk.startswith("myscheme.gov.in/schemes/")
            for i in range(len(idxs)):
                a = idxs[i]
                for j in range(i + 1, len(idxs)):
                    b = idxs[j]
                    if not level_state_compatible(records[a], records[b]):
                        continue
                    if is_unique_scheme_url or name_tokens_similar(records[a], records[b]):
                        if find(a) != find(b):
                            union(a, b)
                            merge_reasons[(a, b)] = f"official_url:{uk}"

    # Fallback merge ONLY when a source lacks state metadata (level is None and state is None):
    # match on exact (dedupe_name_part, raw_slug) so missing-state duplicates collapse safely
    by_name_slug: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        np = dedupe_name_part(rec["name"])
        raw_slug = rec["id"].split("-", 1)[1] if "-" in rec["id"] else rec["id"]
        if np and raw_slug:
            by_name_slug[(np, raw_slug)].append(idx)

    for (np, raw_slug), idxs in by_name_slug.items():
        if len(idxs) > 1:
            has_missing_state = any(records[i].get("level") is None and records[i].get("state") is None for i in idxs)
            if not has_missing_state:
                continue
            anchor = idxs[0]
            for other in idxs[1:]:
                if level_state_compatible(records[anchor], records[other]) and find(anchor) != find(other):
                    union(anchor, other)
                    merge_reasons[(anchor, other)] = f"name_and_slug_missing_state:{np}"

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)

    kept_records: list[dict[str, Any]] = []
    dup_log: list[dict[str, str]] = []

    for cluster_idxs in clusters.values():
        if len(cluster_idxs) == 1:
            kept_records.append(records[cluster_idxs[0]])
            continue

        # Sort by non-null field count desc, then source priority desc
        def rank(i: int) -> tuple[int, int, str]:
            r = records[i]
            return (
                _count_non_null_fields(r),
                SOURCE_PRIORITY.get(r["source_dataset"], 0),
                r["id"],
            )

        sorted_idxs = sorted(cluster_idxs, key=rank, reverse=True)
        winner = dict(records[sorted_idxs[0]])
        winner["source_urls"] = list(winner["source_urls"])
        winner["review_reasons"] = list(winner["review_reasons"])

        also_seen: list[str] = []
        dk_winner = dedupe_key(winner["name"], winner.get("level"), winner.get("state"))

        for loser_idx in sorted_idxs[1:]:
            loser = records[loser_idx]
            for u in loser.get("source_urls", []):
                if u and u not in winner["source_urls"]:
                    winner["source_urls"].append(u)
            if loser["source_dataset"] != winner["source_dataset"] and loser["source_dataset"] not in also_seen:
                also_seen.append(loser["source_dataset"])

            reason = "exact_name_level_state_match"
            if url_match_key(winner.get("official_url")) == url_match_key(loser.get("official_url")) and url_match_key(winner.get("official_url")):
                if dedupe_name_part(winner["name"]) == dedupe_name_part(loser["name"]):
                    reason = "name_level_state_and_official_url"
                else:
                    reason = "official_url_match"
            elif loser.get("level") is None and loser.get("state") is None:
                reason = "name_and_slug_missing_state_in_source"

            dup_log.append({
                "kept_id": winner["id"],
                "merged_id": loser["id"],
                "match_key": dk_winner,
                "reason": reason,
            })

        if also_seen:
            winner["review_reasons"].append(f"also_seen_in: {', '.join(also_seen)}")
            winner["review_reasons"] = list(dict.fromkeys(winner["review_reasons"]))

        kept_records.append(winner)

    # Record possible_duplicate where normalized name matches but level or state differs
    by_name_only: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in kept_records:
        np = dedupe_name_part(rec["name"])
        if np:
            by_name_only[np].append(rec)

    for np, group in by_name_only.items():
        if len(group) > 1:
            base = group[0]
            for other in group[1:]:
                if (base.get("level"), base.get("state")) != (other.get("level"), other.get("state")):
                    dup_log.append({
                        "kept_id": base["id"],
                        "merged_id": other["id"],
                        "match_key": np,
                        "reason": f"possible_duplicate (different level/state: {base.get('level')}/{base.get('state')} vs {other.get('level')}/{other.get('state')})",
                    })

    # Write reports/duplicates.csv
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["kept_id", "merged_id", "match_key", "reason"])
    writer.writeheader()
    writer.writerows(dup_log)
    write_report(REPORTS_DIR / "duplicates.csv", buf.getvalue(), timestamp=timestamp)

    kept_records.sort(key=lambda r: r["id"])
    return kept_records, dup_log


def _extract_fact_numbers(text: str) -> list[str]:
    """Extract numeric tokens (amounts, ages, years, percentages) ignoring list indices."""
    norm = text.translate(INDIC_DIGIT_TRANS)
    # Remove bullet/numbered list prefixes like "1. " or "2) " at line start
    norm = re.sub(r"(?m)^\s*\d{1,2}[\.\)]\s+", " ", norm)
    nums: list[str] = []
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", norm):
        token = m.group(0).replace(",", "")
        # Ignore single-digit small counts (1-9) unless followed by %/lakh/crore/year
        if len(token) == 1 and "." not in token:
            after = norm[m.end() : m.end() + 12].lower()
            if not re.match(r"^\s*(?:%|percent|lakh|crore|year|yr|month|installment)", after):
                continue
        if token.endswith(".0"):
            token = token[:-2]
        if token not in nums:
            nums.append(token)
    return nums


def _build_scheme_fact_corpus(scheme: dict[str, Any]) -> set[str]:
    """Extract normalized numbers (and lakh/crore equivalents) present in a scheme record."""
    parts = [
        scheme.get("summary") or "",
        scheme.get("benefits") or "",
        scheme.get("eligibility_text") or "",
        scheme.get("exclusions") or "",
        " ".join(scheme.get("documents_required") or []),
        " ".join(scheme.get("how_to_apply") or []),
    ]
    elig = scheme.get("eligibility") or {}
    for k in ("min_age", "max_age", "max_income"):
        if elig.get(k) is not None:
            parts.append(str(elig[k]))
    if scheme.get("last_verified"):
        parts.append(scheme["last_verified"])
    combined = " ".join(parts).translate(INDIC_DIGIT_TRANS)

    found: set[str] = set()
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", combined):
        tok = m.group(0).replace(",", "")
        if tok.endswith(".0"):
            tok = tok[:-2]
        found.add(tok)
        # If source text mentions e.g. "5 lakh" or "2 crore", also allow exact numeric match in fact check
        after = combined[m.end() : m.end() + 15].lower()
        if re.match(r"^\s*lakh", after):
            try:
                found.add(str(int(round(float(tok) * 100000))))
            except ValueError:
                pass
        elif re.match(r"^\s*crore", after):
            try:
                found.add(str(int(round(float(tok) * 10000000))))
            except ValueError:
                pass
    return found


def process_qa_datasets(
    schemes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Counter[str]], list[tuple[str, str, str, str, str]]]:
    """Phase 6: Build qa_pairs.jsonl, deduplicate exact Q+A, drop invalid, and fact-check numbers."""
    # Build lookup indexes over verified schemes
    by_slug: dict[str, dict[str, Any]] = {}
    by_name_key: dict[str, dict[str, Any]] = {}
    by_url_key: dict[str, dict[str, Any]] = {}

    for s in schemes:
        # id is <src>-<slug>
        raw_slug = s["id"].split("-", 1)[1] if "-" in s["id"] else s["id"]
        by_slug.setdefault(raw_slug, s)
        nk = dedupe_name_part(s["name"])
        if nk:
            by_name_key.setdefault(nk, s)
        for u in s.get("source_urls", []):
            uk = url_match_key(u)
            if uk:
                by_url_key.setdefault(uk, s)

    scheme_num_cache: dict[str, set[str]] = {}

    def get_scheme_nums(scheme: dict[str, Any]) -> set[str]:
        sid = scheme["id"]
        if sid not in scheme_num_cache:
            scheme_num_cache[sid] = _build_scheme_fact_corpus(scheme)
        return scheme_num_cache[sid]

    qa_sources = [
        (myscheme_4670, RAW_DIR / "MyScheme India 4670 Govt Welfare Schemes", True),
        (adaption_v1, RAW_DIR / "adaption-government-schemes-v1", False),
        (adaption_india_qa, RAW_DIR / "adaption-india-govt-schemes-qa", False),
        (schemes_en_hi, RAW_DIR / "indian government schemes dataset english & hindi", False),
    ]

    qa_records: list[dict[str, Any]] = []
    seen_qa_pairs: set[tuple[str, str]] = set()
    seen_qa_ids: set[str] = set()
    input_counts: dict[str, int] = {}
    drop_counts: dict[str, Counter[str]] = {}
    field_mappings: list[tuple[str, str, str, str, str]] = []

    for mod, folder_path, use_load_qa in qa_sources:
        src = mod.SOURCE_FOLDER
        if not use_load_qa:
            field_mappings.extend(mod.FIELD_MAPPING)
        in_cnt = 0
        drops: Counter[str] = Counter()
        loader = mod.load_qa if use_load_qa else mod.load

        for raw in loader(folder_path):
            in_cnt += 1
            rec, drop_reason = mod.to_qa(raw)
            if rec is None:
                drops[drop_reason or "unknown_drop"] += 1
                continue

            dedupe_pair = (rec["question"].strip().lower(), rec["answer"].strip().lower())
            if dedupe_pair in seen_qa_pairs:
                drops["exact_duplicate_qa"] += 1
                continue
            seen_qa_pairs.add(dedupe_pair)

            # Match to a scheme record for numeric fact-checking
            name_hint = rec.pop("_scheme_name_hint", None)
            url_hint = rec.pop("_official_url_hint", None)
            matched_scheme = None

            if rec["id"].startswith("msfaq-"):
                # msfaq-<slug>-<num>
                parts = rec["id"].split("-")
                if len(parts) >= 3:
                    slug_candidate = "-".join(parts[1:-1])
                    matched_scheme = by_slug.get(slug_candidate)
            if matched_scheme is None and url_hint:
                uk = url_match_key(url_hint)
                if uk:
                    matched_scheme = by_url_key.get(uk)
            if matched_scheme is None and name_hint:
                nk = dedupe_name_part(name_hint)
                if nk:
                    matched_scheme = by_name_key.get(nk)

            ans_nums = _extract_fact_numbers(rec["answer"])
            if ans_nums and matched_scheme is not None:
                scheme_nums = get_scheme_nums(matched_scheme)
                # Also consider lakh/crore numbers in QA answer if matched in scheme_nums
                unmatched = [num for num in ans_nums if num not in scheme_nums]
                if unmatched:
                    rec["source_fact_check"] = "unmatched"
                    rec["needs_review"] = True
                    rec["review_reasons"].append(
                        f"unmatched_fact_numbers({matched_scheme['id']}): {', '.join(unmatched[:8])}"
                    )
                else:
                    rec["source_fact_check"] = "matched"
            else:
                rec["source_fact_check"] = "not_checked"

            uid = rec["id"]
            suffix = 2
            while uid in seen_qa_ids:
                uid = f"{rec['id']}-{suffix}"
                suffix += 1
            rec["id"] = uid
            seen_qa_ids.add(uid)
            qa_records.append(rec)

        key_name = f"{src} (FAQs)" if use_load_qa else src
        input_counts[key_name] = in_cnt
        drop_counts[key_name] = drops

    return qa_records, input_counts, drop_counts, field_mappings


def validate_outputs(
    schemes: list[dict[str, Any]],
    qa_pairs: list[dict[str, Any]],
    timestamp: str,
) -> dict[str, Any]:
    """Phase 8: Run all validation checks and write reports/validation.md."""
    schema_errors: list[str] = []
    ids_seen: set[str] = set()
    dup_ids: list[str] = []
    null_official_urls: list[str] = []
    invalid_official_urls: list[str] = []
    state_missing_errors: list[str] = []
    age_errors: list[str] = []
    empty_name_summary: list[str] = []
    html_or_share_hits: list[str] = []
    missing_provenance: list[str] = []
    reason_counts: Counter[str] = Counter()
    needs_review_count = 0

    for rec in schemes:
        # 1. Required fields and types
        if set(rec.keys()) != set(REQUIRED_SCHEME_FIELDS.keys()):
            schema_errors.append(f"{rec.get('id')}: key mismatch")
        else:
            for k, types in REQUIRED_SCHEME_FIELDS.items():
                if not isinstance(rec[k], types):
                    schema_errors.append(f"{rec.get('id')}.{k}: wrong type {type(rec[k]).__name__}")
            elig = rec["eligibility"]
            if set(elig.keys()) != set(REQUIRED_ELIGIBILITY_FIELDS.keys()):
                schema_errors.append(f"{rec.get('id')}.eligibility: key mismatch")
            else:
                for ek, etypes in REQUIRED_ELIGIBILITY_FIELDS.items():
                    if not isinstance(elig[ek], etypes):
                        schema_errors.append(f"{rec.get('id')}.eligibility.{ek}: wrong type")

        # 2. Unique ID
        rid = rec["id"]
        if rid in ids_seen:
            dup_ids.append(rid)
        ids_seen.add(rid)

        # 3. official_url valid https or null
        ourl = rec["official_url"]
        if ourl is None:
            null_official_urls.append(rid)
        elif not is_valid_https_url(ourl):
            invalid_official_urls.append(f"{rid}: {ourl}")

        # 4. level = state implies state non-null
        if rec["level"] == "state" and not rec["state"]:
            state_missing_errors.append(rid)

        # 5. min_age <= max_age
        min_a = rec["eligibility"]["min_age"]
        max_a = rec["eligibility"]["max_age"]
        if min_a is not None and max_a is not None and min_a > max_a:
            age_errors.append(f"{rid}: {min_a} > {max_a}")

        # 6. name and summary non-empty
        if not (rec["name"] and rec["name"].strip()) or not (rec["summary"] and rec["summary"].strip()):
            empty_name_summary.append(rid)

        # 7. No HTML tags or "Share on"
        for field in ("name", "summary", "benefits", "eligibility_text", "exclusions"):
            val = rec.get(field)
            if isinstance(val, str) and (HTML_CHECK_RE.search(val) or "Share on" in val):
                html_or_share_hits.append(f"{rid}.{field}")
        for field in ("documents_required", "how_to_apply"):
            for item in rec.get(field, []):
                if HTML_CHECK_RE.search(item) or "Share on" in item:
                    html_or_share_hits.append(f"{rid}.{field}")

        # 8. Provenance non-empty
        if not rec["source_dataset"] or not rec["source_license"]:
            missing_provenance.append(rid)

        # 9. needs_review
        if rec["needs_review"]:
            needs_review_count += 1
        for r in rec["review_reasons"]:
            # Group also_seen_in for cleaner summary
            key = "also_seen_in" if r.startswith("also_seen_in:") else r
            reason_counts[key] += 1

    # 10. QA pairs unmatched count & HTML check
    unmatched_qa_count = sum(1 for q in qa_pairs if q["source_fact_check"] == "unmatched")
    qa_html_hits = sum(
        1
        for q in qa_pairs
        if HTML_CHECK_RE.search(q["question"])
        or HTML_CHECK_RE.search(q["answer"])
        or "Share on" in q["question"]
        or "Share on" in q["answer"]
    )

    checks = [
        ("Required fields and types (schemes)", len(schema_errors) == 0, len(schema_errors)),
        ("Unique scheme IDs", len(dup_ids) == 0, len(dup_ids)),
        ("official_url is valid https URL or null", len(invalid_official_urls) == 0, len(invalid_official_urls)),
        ("level == 'state' implies non-null state", len(state_missing_errors) == 0, len(state_missing_errors)),
        ("min_age <= max_age when both exist", len(age_errors) == 0, len(age_errors)),
        ("name and summary are non-empty", len(empty_name_summary) == 0, len(empty_name_summary)),
        ("No HTML tags or 'Share on' in scheme text fields", len(html_or_share_hits) == 0, len(html_or_share_hits)),
        ("No HTML tags or 'Share on' in QA text fields", qa_html_hits == 0, qa_html_hits),
        ("Non-empty source_dataset and source_license", len(missing_provenance) == 0, len(missing_provenance)),
    ]

    lines = [
        "# Dataset Validation Report",
        "",
        "| Check | Status | Failures |",
        "|---|---|---:|",
    ]
    for label, ok, fail_cnt in checks:
        lines.append(f"| {label} | {'PASS' if ok else 'FAIL'} | {fail_cnt} |")

    lines.extend([
        "",
        "## Key Counts",
        "",
        f"- **Total scheme records**: {len(schemes)}",
        f"- **Records with `official_url = null`**: {len(null_official_urls)}",
        f"- **Records with `needs_review = true`**: {needs_review_count}",
        f"- **Total QA pairs**: {len(qa_pairs)}",
        f"- **QA pairs with `source_fact_check = \"unmatched\"`**: {unmatched_qa_count}",
        "",
        "## Top 10 `review_reasons`",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ])
    for reason, cnt in reason_counts.most_common(10):
        lines.append(f"| `{reason}` | {cnt} |")

    lines.extend([
        "",
        "## Records with `official_url = null`",
        "",
    ])
    if null_official_urls:
        lines.append(f"Total: {len(null_official_urls)} records:")
        for nid in null_official_urls[:100]:
            lines.append(f"- `{nid}`")
        if len(null_official_urls) > 100:
            lines.append(f"- ... and {len(null_official_urls) - 100} more (see `data/merged/needs_review.jsonl`)")
    else:
        lines.append("None (0 records have `official_url = null`).")

    if schema_errors or dup_ids or invalid_official_urls or html_or_share_hits:
        lines.extend(["", "## Failure Details (first 20)", ""])
        for err in (schema_errors + dup_ids + invalid_official_urls + html_or_share_hits)[:20]:
            lines.append(f"- `{err}`")

    write_report(REPORTS_DIR / "validation.md", "\n".join(lines), timestamp=timestamp)
    return {
        "passed_all": all(ok for _, ok, _ in checks),
        "required_and_unique_passed": len(schema_errors) == 0 and len(dup_ids) == 0,
        "null_official_urls": len(null_official_urls),
        "needs_review_count": needs_review_count,
        "unmatched_qa_count": unmatched_qa_count,
        "reason_counts": reason_counts,
    }


def write_merged_outputs(
    schemes: list[dict[str, Any]],
    qa_pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. schemes.jsonl
    with (MERGED_DIR / "schemes.jsonl").open("w", encoding="utf-8") as f:
        for s in schemes:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 2. needs_review.jsonl
    needs_review = [s for s in schemes if s["needs_review"]]
    with (MERGED_DIR / "needs_review.jsonl").open("w", encoding="utf-8") as f:
        for s in needs_review:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 3. schemes.csv (lists joined by " | ")
    csv_fields = [
        "id",
        "name",
        "level",
        "state",
        "category",
        "summary",
        "benefits",
        "eligibility_text",
        "eligibility_occupation",
        "eligibility_gender",
        "eligibility_min_age",
        "eligibility_max_age",
        "eligibility_max_income",
        "eligibility_social_category",
        "eligibility_other_conditions",
        "exclusions",
        "documents_required",
        "how_to_apply",
        "official_url",
        "source_urls",
        "source_dataset",
        "source_license",
        "status",
        "last_verified",
        "language",
        "needs_review",
        "review_reasons",
    ]
    with (MERGED_DIR / "schemes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for s in schemes:
            elig = s["eligibility"]
            writer.writerow({
                "id": s["id"],
                "name": s["name"],
                "level": s["level"],
                "state": s["state"],
                "category": s["category"],
                "summary": s["summary"],
                "benefits": s["benefits"],
                "eligibility_text": s["eligibility_text"],
                "eligibility_occupation": " | ".join(elig["occupation"]),
                "eligibility_gender": elig["gender"],
                "eligibility_min_age": elig["min_age"],
                "eligibility_max_age": elig["max_age"],
                "eligibility_max_income": elig["max_income"],
                "eligibility_social_category": " | ".join(elig["social_category"]),
                "eligibility_other_conditions": " | ".join(elig["other_conditions"]),
                "exclusions": s["exclusions"],
                "documents_required": " | ".join(s["documents_required"]),
                "how_to_apply": " | ".join(s["how_to_apply"]),
                "official_url": s["official_url"],
                "source_urls": " | ".join(s["source_urls"]),
                "source_dataset": s["source_dataset"],
                "source_license": s["source_license"],
                "status": s["status"],
                "last_verified": s["last_verified"],
                "language": s["language"],
                "needs_review": s["needs_review"],
                "review_reasons": " | ".join(s["review_reasons"]),
            })

    # 4. qa_pairs.jsonl
    with (MERGED_DIR / "qa_pairs.jsonl").open("w", encoding="utf-8") as f:
        for q in qa_pairs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    return needs_review


def write_summary_report(
    *,
    inspection: dict[str, Any],
    scheme_in_counts: dict[str, int],
    scheme_drop_counts: dict[str, Counter[str]],
    parsed_schemes: list[dict[str, Any]],
    merged_schemes: list[dict[str, Any]],
    dup_log: list[dict[str, str]],
    qa_in_counts: dict[str, int],
    qa_drop_counts: dict[str, Counter[str]],
    qa_pairs: list[dict[str, Any]],
    val_stats: dict[str, Any],
    timestamp: str,
) -> None:
    parsed_by_src = Counter(r["source_dataset"] for r in parsed_schemes)
    kept_by_src = Counter(r["source_dataset"] for r in merged_schemes)
    qa_kept_by_src = Counter(q["source_dataset"] for q in qa_pairs)
    qa_unmatched_by_src = Counter(
        q["source_dataset"] for q in qa_pairs if q["source_fact_check"] == "unmatched"
    )
    qa_matched_by_src = Counter(
        q["source_dataset"] for q in qa_pairs if q["source_fact_check"] == "matched"
    )

    cat_counts = Counter(r["category"] or "null" for r in merged_schemes)
    level_counts = Counter(r["level"] or "null" for r in merged_schemes)
    state_counts = Counter(r["state"] or "Central / Unspecified" for r in merged_schemes)
    scheme_lang = Counter(r["language"] for r in merged_schemes)
    qa_lang = Counter(q["language"] for q in qa_pairs)

    merged_count = sum(1 for d in dup_log if not d["reason"].startswith("possible_duplicate"))
    possible_dup_count = sum(1 for d in dup_log if d["reason"].startswith("possible_duplicate"))
    total_scheme_dropped = sum(sum(c.values()) for c in scheme_drop_counts.values())
    total_qa_dropped = sum(sum(c.values()) for c in qa_drop_counts.values())

    # Licenses mapped to folders
    lic_map: dict[str, list[str]] = defaultdict(list)
    for f in inspection["folders"]:
        lic_map[f["card"]["license"]].append(f["folder"])

    # Read decisions.md summary points
    decisions_path = REPORTS_DIR / "decisions.md"
    decisions_text = decisions_path.read_text(encoding="utf-8") if decisions_path.exists() else ""

    # Select top 20 items for "NEEDS YOUR REVIEW"
    # Prioritize unmatched QA facts and high-traffic / closed / missing-URL schemes
    review_items: list[str] = []
    unmatched_qas = [q for q in qa_pairs if q["source_fact_check"] == "unmatched"]
    # Prefer high-traffic unmatched QAs first
    unmatched_qas.sort(
        key=lambda q: (
            0 if any(kw in (q.get("topic") or "").lower() or kw in q["question"].lower() for kw in HIGH_TRAFFIC_KEYWORDS) else 1,
            q["id"],
        )
    )
    for q in unmatched_qas[:10]:
        review_items.append(
            f"- **[QA Unmatched Fact]** `{q['id']}` ({q['source_dataset']}, topic: `{q['topic']}`): {q['review_reasons'][0]} — Q: \"{q['question'][:110]}...\""
        )

    flagged_schemes = [s for s in merged_schemes if s["needs_review"]]
    flagged_schemes.sort(
        key=lambda s: (
            0 if any(kw in s["name"].lower() for kw in HIGH_TRAFFIC_KEYWORDS) else 1,
            0 if ("missing_official_url" in s["review_reasons"] or "status_closed" in s["review_reasons"]) else 1,
            -len(s["review_reasons"]),
            s["id"],
        )
    )
    for s in flagged_schemes[: 20 - len(review_items)]:
        reasons_str = ", ".join(r for r in s["review_reasons"] if not r.startswith("also_seen_in:"))
        loc_str = s["state"] or ("Central" if s["level"] == "central" else "State unspecified")
        review_items.append(
            f"- **[Scheme Review]** `{s['id']}` — **{s['name']}** (`{s['level']}` / `{loc_str}`): `{reasons_str}`"
        )

    lines = [
        "# Dataset Build Summary Report",
        "",
        "## 1. Input & Output Counts per Folder",
        "",
        "### Scheme Sources (`rag_schemes`)",
        "",
        "| Source Folder | Input Rows | Parsed | Dropped | Merged Out | Final Kept | Drop Reasons |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for src, in_cnt in scheme_in_counts.items():
        p_cnt = parsed_by_src[src]
        d_cnt = sum(scheme_drop_counts[src].values())
        k_cnt = kept_by_src[src]
        m_cnt = p_cnt - k_cnt
        reasons = ", ".join(f"{k}:{v}" for k, v in scheme_drop_counts[src].items()) or "none"
        lines.append(f"| `{src}` | {in_cnt} | {p_cnt} | {d_cnt} | {m_cnt} | {k_cnt} | {reasons} |")

    lines.extend([
        "",
        f"- **Total scheme records parsed**: {len(parsed_schemes)}",
        f"- **Total scheme records dropped in adapters**: {total_scheme_dropped}",
        f"- **Total duplicates merged**: {merged_count} (plus {possible_dup_count} `possible_duplicate` cross-level/state pairs logged)",
        f"- **Total final unique schemes in `schemes.jsonl`**: {len(merged_schemes)}",
        f"- **Total schemes flagged `needs_review = true`**: {val_stats['needs_review_count']}",
        "",
        "### QA Sources (`qa_finetune` + MyScheme FAQs)",
        "",
        "| Source Dataset | Input Pairs | Kept | Dropped | Matched Facts | Unmatched Facts | Drop Reasons |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for src, in_cnt in qa_in_counts.items():
        base_src = src.replace(" (FAQs)", "")
        k_cnt = qa_kept_by_src[base_src]
        d_cnt = sum(qa_drop_counts[src].values())
        m_cnt = qa_matched_by_src[base_src]
        u_cnt = qa_unmatched_by_src[base_src]
        reasons = ", ".join(f"{k}:{v}" for k, v in qa_drop_counts[src].items()) or "none"
        lines.append(f"| `{src}` | {in_cnt} | {k_cnt} | {d_cnt} | {m_cnt} | {u_cnt} | {reasons} |")

    lines.extend([
        "",
        f"- **Total final QA pairs in `qa_pairs.jsonl`**: {len(qa_pairs)}",
        f"- **Total QA pairs dropped**: {total_qa_dropped}",
        f"- **Total QA pairs with `source_fact_check = \"unmatched\"`**: {val_stats['unmatched_qa_count']}",
        "",
        "### Language-Only & Excluded Sources (Phase 7 & Phase 2)",
        "",
        "- **`AI4Bharat IndicAlign`** (`language_only`, license: `cc-by-4.0`): 47 `.parquet` files present on disk as unhydrated Git LFS pointers (0 readable rows locally). Left untouched and excluded from `schemes.jsonl` and `qa_pairs.jsonl`.",
        "- **`marathi_news_headlines`** (`language_only`, license: `not stated`): 12,092 Marathi news headline classification rows (`train.csv`: 9,673, `valid.csv`: 2,419). Left untouched and excluded from `schemes.jsonl` and `qa_pairs.jsonl`.",
        "- **`indian-government-schemes-data-analysis.ipynb`** (`exclude`, moved to `data/raw/_excluded/`): Jupyter analysis notebook code, not dataset records.",
        "- **`Indian Govt Schemes Data - July 2026`** (`exclude`, duplicate of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, 3,534 rows, license: `not stated`): Excluded (0 unique fields over AarogyaMitra).",
        "- **`Indian Government Schemes Data - September 2026`** (`exclude`, duplicate subset of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, 502 rows, license: `not stated`): Excluded (100% identical subset).",
        "- **`added_schemes_csv`** (`exclude`, duplicate of `indian-government-schemes-2025`, 4,693 rows, license: `not stated`): Excluded (100% SHA-256 byte-for-byte duplicate of `indian-government-schemes-2025/Schemes.csv`).",
        "- **`added_indian_govt_schemes_en_hi`** (`exclude`, duplicate of `indian government schemes dataset english & hindi`, 3,473 rows, license: `not stated`): Excluded (100% SHA-256 byte-for-byte duplicate).",
        "- **`Indian Government Scheme Eligibility Dataset`** (`exclude`, 1,500 rows, license: `not stated`): Excluded (synthetic/inaccurate eligibility mappings).",
        "- **`sakhi`** (`exclude`, 2,558 parquet rows across 4 files, license: `cc-by-4.0`): Excluded (clinical maternal-health QA benchmark, out of scope).",
        "- **`IndianLegal-QA` & `indian-legal-documents`** (`exclude`, moved to `data/raw/_excluded/`): Legal domain out of scope.",
        "",
        "## 2. Breakdown by Category, Level, and State",
        "",
        "### By Category",
        "",
        "| Category | Count |",
        "|---|---:|",
    ])
    for cat, cnt in cat_counts.most_common():
        lines.append(f"| {cat} | {cnt} |")

    lines.extend([
        "",
        "### By Level",
        "",
        "| Level | Count |",
        "|---|---:|",
    ])
    for lvl, cnt in level_counts.most_common():
        lines.append(f"| {lvl} | {cnt} |")

    lines.extend([
        "",
        "### By State / UT (Top 20)",
        "",
        "| State / UT | Count |",
        "|---|---:|",
    ])
    for st, cnt in state_counts.most_common(20):
        lines.append(f"| {st} | {cnt} |")

    lines.extend([
        "",
        "## 3. Language Share",
        "",
        f"- **Schemes (`schemes.jsonl`)**: `en`: {scheme_lang['en']} ({scheme_lang['en']/max(1,len(merged_schemes)):.2%}), `other`: {scheme_lang['other']} ({scheme_lang['other']/max(1,len(merged_schemes)):.2%})",
        f"- **QA Pairs (`qa_pairs.jsonl`)**: `en`: {qa_lang['en']} ({qa_lang['en']/max(1,len(qa_pairs)):.2%}), `other`: {qa_lang['other']} ({qa_lang['other']/max(1,len(qa_pairs)):.2%})",
        "",
        "## 4. Licenses Found Across All Inspected Folders",
        "",
        "| License | Folders |",
        "|---|---|",
    ])
    for lic, folders in sorted(lic_map.items()):
        lines.append(f"| `{lic}` | {', '.join(f'`{x}`' for x in folders)} |")

    lines.extend([
        "",
        "## 5. Full Decisions Log (`reports/decisions.md`)",
        "",
        decisions_text.strip(),
        "",
        "## 6. NEEDS YOUR REVIEW (Top 20 Priority Items)",
        "",
        *review_items,
        "",
    ])

    write_report(REPORTS_DIR / "summary.md", "\n".join(lines), timestamp=timestamp)


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Starting dataset build pipeline (run timestamp={timestamp})...")

    # Phase 1: Inventory
    inspection = generate_inspection_reports(timestamp=timestamp)
    print("Phase 1 complete: reports/inspection.md, reports/inspection_summary.csv")

    # Phase 3 & 4: Per-source scheme adapters -> data/parsed/
    parsed_schemes, scheme_in_counts, scheme_drop_counts, scheme_mappings = run_scheme_adapters(timestamp)
    print(f"Phases 3-4 complete: {len(parsed_schemes)} parsed schemes written to data/parsed/")

    # Phase 5: Deduplicate schemes
    merged_schemes, dup_log = deduplicate_schemes(parsed_schemes, timestamp)
    print(f"Phase 5 complete: {len(merged_schemes)} unique schemes ({len(dup_log)} duplicate log entries)")

    # Phase 6: QA pairs
    qa_pairs, qa_in_counts, qa_drop_counts, qa_mappings = process_qa_datasets(merged_schemes)
    print(f"Phase 6 complete: {len(qa_pairs)} QA pairs kept")

    # Write combined reports/field_mapping.csv
    all_mappings = scheme_mappings + qa_mappings
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["source_folder", "source_field", "target_field", "transform", "notes"])
    writer.writerows(all_mappings)
    write_report(REPORTS_DIR / "field_mapping.csv", buf.getvalue(), timestamp=timestamp)

    # Phase 9 outputs
    write_merged_outputs(merged_schemes, qa_pairs)
    print("Phase 9 merged files written to data/merged/")

    # Phase 8: Validation
    val_stats = validate_outputs(merged_schemes, qa_pairs, timestamp)
    print(f"Phase 8 validation complete: passed_all={val_stats['passed_all']}")

    # Phase 9: Summary report
    write_summary_report(
        inspection=inspection,
        scheme_in_counts=scheme_in_counts,
        scheme_drop_counts=scheme_drop_counts,
        parsed_schemes=parsed_schemes,
        merged_schemes=merged_schemes,
        dup_log=dup_log,
        qa_in_counts=qa_in_counts,
        qa_drop_counts=qa_drop_counts,
        qa_pairs=qa_pairs,
        val_stats=val_stats,
        timestamp=timestamp,
    )
    print("Phase 9 complete: reports/summary.md written.")
    if not val_stats["required_and_unique_passed"]:
        raise SystemExit("Validation failed required-fields or unique-id check!")


if __name__ == "__main__":
    main()
