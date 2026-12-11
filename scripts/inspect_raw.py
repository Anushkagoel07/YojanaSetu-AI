"""Phase 1 inventory script for all raw dataset folders in data/raw/."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pymupdf  # PyMuPDF

from utils import REPORTS_DIR, write_report

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

CARD_FILENAMES = {
    "readme.md",
    "readme",
    "readme.txt",
    "dataset_card",
    "dataset_card.md",
    "license",
    "license.txt",
    "license.md",
    "metadata.json",
    "dataset_infos.json",
    "dataset_info.json",
    "croissant.json",
}

NON_LATIN_INDIC_RE = re.compile(r"[\u0900-\u0D7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Phase 2 classification metadata per raw folder
FOLDER_CLASSIFICATIONS: dict[str, dict[str, str]] = {
    "indian-government-schemes-2025": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "rag_schemes",
        "duplicate_of": "",
        "language": "en (0.26% Indic)",
    },
    "MyScheme India 4670 Govt Welfare Schemes": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts + QA pairs",
        "keep_for": "rag_schemes",
        "duplicate_of": "",
        "language": "en (0.28% Indic)",
    },
    "AarogyaMitra -Rural Healthcare & AI Knowledge Base": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "rag_schemes",
        "duplicate_of": "",
        "language": "en (0.17% Indic)",
    },
    "updated_data": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "rag_schemes",
        "duplicate_of": "",
        "language": "en",
    },
    "indian_government_schemes_enriched": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "rag_schemes",
        "duplicate_of": "",
        "language": "en",
    },
    "marathi_news_headlines": {
        "content_guess": "language data",
        "confidence": "high",
        "content_type": "language data (Marathi news headline classification)",
        "keep_for": "language_only",
        "duplicate_of": "",
        "language": "mr (100% Marathi)",
    },
    "added_schemes_csv": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts (exact SHA-256 duplicate)",
        "keep_for": "exclude",
        "duplicate_of": "indian-government-schemes-2025",
        "language": "en (0.26% Indic)",
    },
    "added_indian_govt_schemes_en_hi": {
        "content_guess": "QA pairs",
        "confidence": "high",
        "content_type": "QA pairs (exact SHA-256 duplicate)",
        "keep_for": "exclude",
        "duplicate_of": "indian government schemes dataset english & hindi",
        "language": "hi+en (100% bilingual)",
    },
    "Indian Govt Schemes Data - July 2026": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "exclude",
        "duplicate_of": "AarogyaMitra -Rural Healthcare & AI Knowledge Base",
        "language": "en (0.17% Indic)",
    },
    "Indian Government Schemes Data - September 2026": {
        "content_guess": "scheme facts",
        "confidence": "high",
        "content_type": "scheme facts",
        "keep_for": "exclude",
        "duplicate_of": "AarogyaMitra -Rural Healthcare & AI Knowledge Base",
        "language": "en (0% Indic)",
    },
    "adaption-government-schemes-v1": {
        "content_guess": "QA pairs",
        "confidence": "high",
        "content_type": "QA pairs",
        "keep_for": "qa_finetune",
        "duplicate_of": "",
        "language": "multilingual (94.29% Indic, en)",
    },
    "adaption-india-govt-schemes-qa": {
        "content_guess": "QA pairs",
        "confidence": "medium",
        "content_type": "QA pairs",
        "keep_for": "qa_finetune",
        "duplicate_of": "",
        "language": "multilingual (48.61% Indic, en)",
    },
    "indian government schemes dataset english & hindi": {
        "content_guess": "QA pairs",
        "confidence": "high",
        "content_type": "QA pairs",
        "keep_for": "qa_finetune",
        "duplicate_of": "",
        "language": "hi+en (100% bilingual)",
    },
    "Indian Government Scheme Eligibility Dataset": {
        "content_guess": "other",
        "confidence": "high",
        "content_type": "other (synthetic eligibility table)",
        "keep_for": "exclude",
        "duplicate_of": "",
        "language": "en",
    },
    "AI4Bharat IndicAlign": {
        "content_guess": "language data",
        "confidence": "high",
        "content_type": "language data (unhydrated Git LFS pointers)",
        "keep_for": "language_only",
        "duplicate_of": "",
        "language": "multilingual Indic (0 local rows; LFS pointers)",
    },
    "sakhi": {
        "content_guess": "other",
        "confidence": "high",
        "content_type": "other (clinical maternal-health QA)",
        "keep_for": "exclude",
        "duplicate_of": "",
        "language": "en+hi+mr",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def truncate_val(val: Any, limit: int = 200) -> Any:
    if isinstance(val, str):
        s = val.replace("\r", " ").replace("\n", " ")
        return s[:limit] + ("..." if len(s) > limit else "")
    if isinstance(val, dict):
        return {k: truncate_val(v, limit) for k, v in list(val.items())[:15]}
    if isinstance(val, list):
        return [truncate_val(v, limit) for v in val[:10]]
    return val


def has_indic_script(obj: Any) -> tuple[bool, bool]:
    text = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    return bool(DEVANAGARI_RE.search(text)), bool(NON_LATIN_INDIC_RE.search(text))


def is_git_lfs_pointer(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            head = f.read(256)
        if head.startswith(b"version https://git-lfs.github.com"):
            return head.decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


def detect_encoding_and_read_csv(path: Path) -> dict[str, Any]:
    lfs = is_git_lfs_pointer(path)
    if lfs:
        return {
            "format": "git_lfs_pointer (not_downloaded_csv)",
            "row_count": 0,
            "header": [],
            "samples": [{"raw_head": lfs}],
            "error": "File is a Git LFS pointer.",
        }
    encodings = ["utf-8", "utf-8-sig", "cp1252"]
    last_err = None
    sample_text = ""
    enc = "utf-8"
    for candidate in encodings:
        try:
            with path.open("r", encoding=candidate, newline="") as f:
                sample_text = f.read(65536)
            enc = candidate
            break
        except UnicodeDecodeError as e:
            last_err = e
    else:
        return {"format": "csv/unreadable", "error": str(last_err)}

    # If utf-8 succeeded and BOM exists, record utf-8-sig
    if enc == "utf-8" and sample_text.startswith("\ufeff"):
        enc = "utf-8-sig"
        sample_text = sample_text.lstrip("\ufeff")

    first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
    if "\t" in first_line and first_line.count("\t") >= first_line.count(","):
        delimiter = "\t"
    else:
        try:
            dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

    csv.field_size_limit(10_000_000)
    rows_count = 0
    samples: list[dict[str, Any]] = []
    header: list[str] = []
    dev_count = 0
    indic_count = 0

    with path.open("r", encoding=enc, newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration:
            return {
                "format": "tsv" if delimiter == "\t" else "csv",
                "encoding": enc,
                "delimiter": repr(delimiter),
                "header": [],
                "row_count": 0,
                "samples": [],
                "devanagari_share": 0.0,
                "indic_share": 0.0,
            }
        for row in reader:
            rows_count += 1
            rec = {
                (header[i] if i < len(header) else f"_extra_{i}"): (
                    row[i] if i < len(row) else None
                )
                for i in range(max(len(header), len(row)))
            }
            if len(samples) < 3:
                samples.append(truncate_val(rec))
            has_dev, has_ind = has_indic_script(" ".join(str(x) for x in row))
            if has_dev:
                dev_count += 1
            if has_ind:
                indic_count += 1

    return {
        "format": "tsv" if delimiter == "\t" else "csv",
        "encoding": enc,
        "delimiter": repr(delimiter),
        "header": header,
        "row_count": rows_count,
        "record_count": rows_count,
        "samples": samples,
        "devanagari_share": (dev_count / rows_count) if rows_count else 0.0,
        "indic_share": (indic_count / rows_count) if rows_count else 0.0,
    }


def inspect_json_or_jsonl(path: Path) -> dict[str, Any]:
    lfs = is_git_lfs_pointer(path)
    if lfs:
        return {
            "format": "git_lfs_pointer (not_downloaded_json)",
            "record_count": 0,
            "keys": [],
            "samples": [{"raw_head": lfs}],
            "error": "File is a Git LFS pointer.",
        }
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        head = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                head = ch
                break

    if not head:
        return {"format": "empty_json", "record_count": 0, "keys": [], "samples": []}

    if head == "[":
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, list):
                keys = list(data[0].keys()) if data and isinstance(data[0], dict) else []
                dev_count = sum(1 for r in data if has_indic_script(r)[0])
                indic_count = sum(1 for r in data if has_indic_script(r)[1])
                n = len(data)
                return {
                    "format": "json_array",
                    "keys": keys,
                    "record_count": n,
                    "samples": [truncate_val(r) for r in data[:3]],
                    "devanagari_share": (dev_count / n) if n else 0.0,
                    "indic_share": (indic_count / n) if n else 0.0,
                }
        except json.JSONDecodeError:
            pass

    if head == "{":
        is_jsonl = False
        with path.open("r", encoding="utf-8-sig") as f:
            line1 = f.readline().strip()
            line2 = f.readline().strip()
            if line1 and line2:
                try:
                    json.loads(line1)
                    json.loads(line2)
                    is_jsonl = True
                except json.JSONDecodeError:
                    is_jsonl = False
        if not is_jsonl:
            try:
                with path.open("r", encoding="utf-8-sig") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    keys = list(obj.keys())
                    has_dev, has_ind = has_indic_script(obj)
                    return {
                        "format": "json_object",
                        "keys": keys,
                        "record_count": 1,
                        "samples": [truncate_val(obj)],
                        "devanagari_share": 1.0 if has_dev else 0.0,
                        "indic_share": 1.0 if has_ind else 0.0,
                    }
            except json.JSONDecodeError:
                pass

    count = 0
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    samples: list[Any] = []
    dev_count = 0
    indic_count = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            count += 1
            if isinstance(rec, dict):
                for k in rec.keys():
                    if k not in seen_keys:
                        seen_keys.add(k)
                        all_keys.append(k)
            if len(samples) < 3:
                samples.append(truncate_val(rec))
            has_dev, has_ind = has_indic_script(rec)
            if has_dev:
                dev_count += 1
            if has_ind:
                indic_count += 1

    return {
        "format": "jsonl",
        "keys": all_keys,
        "record_count": count,
        "samples": samples,
        "devanagari_share": (dev_count / count) if count else 0.0,
        "indic_share": (indic_count / count) if count else 0.0,
    }


def inspect_parquet(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        head = f.read(256)
        f.seek(0, os.SEEK_END)
        size = f.tell()
        tail = b""
        if size >= 4:
            f.seek(max(0, size - 4))
            tail = f.read(4)
    if head.startswith(b"version https://git-lfs.github.com"):
        return {
            "format": "git_lfs_pointer (not_downloaded_parquet)",
            "record_count": 0,
            "keys": [],
            "samples": [{"raw_head": head.decode("utf-8", errors="replace")}],
            "error": "File is a Git LFS pointer, not actual Parquet binary.",
        }
    if not (head.startswith(b"PAR1") and tail == b"PAR1"):
        return {
            "format": "invalid_parquet",
            "record_count": 0,
            "keys": [],
            "samples": [{"raw_head": head[:120].decode("utf-8", errors="replace")}],
            "error": "Parquet PAR1 magic bytes missing.",
        }
    try:
        pf = pq.ParquetFile(path)
    except Exception as e:
        return {
            "format": "corrupt_parquet",
            "record_count": 0,
            "keys": [],
            "samples": [],
            "error": str(e),
        }

    schema = pf.schema_arrow
    fields = [f.name for f in schema]
    schema_str = [f"{f.name}: {f.type}" for f in schema]
    num_rows = pf.metadata.num_rows
    table = pf.read_row_group(0) if pf.num_row_groups > 0 else pf.read()
    rows = table.to_pylist()
    samples = [truncate_val(r) for r in rows[:3]]
    dev_count = 0
    indic_count = 0
    total_checked = 0
    for batch in pf.iter_batches(batch_size=5000):
        for r in batch.to_pylist():
            total_checked += 1
            has_dev, has_ind = has_indic_script(r)
            if has_dev:
                dev_count += 1
            if has_ind:
                indic_count += 1
    return {
        "format": "parquet",
        "keys": fields,
        "schema": schema_str,
        "record_count": num_rows,
        "samples": samples,
        "devanagari_share": (dev_count / total_checked) if total_checked else 0.0,
        "indic_share": (indic_count / total_checked) if total_checked else 0.0,
    }


def inspect_pdf(path: Path) -> dict[str, Any]:
    doc = pymupdf.open(path)
    pages = len(doc)
    text_chars = sum(len(page.get_text("text").strip()) for page in doc)
    sample_text = doc[0].get_text("text")[:200] if pages > 0 else ""
    return {
        "format": "pdf",
        "page_count": pages,
        "extractable_text": text_chars > 0,
        "samples": [{"page_1_preview": sample_text}],
        "record_count": pages,
    }


def extract_card_info(card_paths: list[Path]) -> dict[str, Any]:
    license_found = None
    source_found = None
    descriptions: list[str] = []

    for p in card_paths:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        name_lower = p.name.lower()

        if name_lower.startswith("license"):
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            license_found = first_line[:120] if first_line else "present (empty)"
            continue

        if name_lower == "croissant.json":
            try:
                cj = json.loads(text)
                if cj.get("license"):
                    license_found = str(cj["license"])
                if cj.get("url") or cj.get("publisher"):
                    source_found = str(cj.get("url") or cj.get("publisher"))
                if cj.get("description"):
                    descriptions.append(str(cj["description"])[:300])
            except Exception:
                pass
            continue

        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                fm = parts[1]
                m_lic = re.search(r"(?im)^license:\s*(.+)$", fm)
                if m_lic and not license_found:
                    val = m_lic.group(1).strip().strip("'\"")
                    if val and val != "[]":
                        license_found = val
                m_src = re.search(r"(?im)^(?:source|homepage|repository):\s*(.+)$", fm)
                if m_src and not source_found:
                    source_found = m_src.group(1).strip().strip("'\"")

        if not license_found:
            m = re.search(r"(?im)(?:^|\b)license\s*[:\-]\s*([^\n]+)", text)
            if m:
                val = m.group(1).strip()[:120]
                if val and val != "[]":
                    license_found = val
        if not source_found:
            m = re.search(r"(?im)(?:source|dataset url|homepage|myscheme)\s*[:\-]?\s*(https?://\S+)", text)
            if m:
                source_found = m.group(1).strip()

        body = text.split("---", 2)[2] if text.startswith("---") and len(text.split("---", 2)) >= 3 else text
        clean_lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if clean_lines:
            descriptions.append(" ".join(clean_lines[:3])[:300])

    # Normalize license URI to standard tag if recognizable
    if license_found and "creativecommons.org/licenses/by/4.0" in license_found:
        license_found = "cc-by-4.0"

    return {
        "license": license_found or "not stated",
        "stated_source": source_found or "not stated",
        "description": " | ".join(descriptions)[:500] if descriptions else "none",
        "card_files": [p.name for p in card_paths],
    }


def inspect_all() -> dict[str, Any]:
    folders = sorted(
        [d for d in RAW_DIR.iterdir() if d.is_dir() and d.name != "_excluded"],
        key=lambda p: p.name.lower(),
    )
    results = []
    hash_map: dict[str, list[str]] = {}

    for folder in folders:
        files_info = []
        card_paths = []
        data_files_info = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in sorted(dirs) if d != ".git"]
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel = fpath.relative_to(folder).as_posix()
                ext = fpath.suffix.lower()
                size = fpath.stat().st_size
                fhash = sha256_file(fpath)
                hash_map.setdefault(fhash, []).append(f"{folder.name}/{rel}")
                files_info.append({
                    "rel_path": rel,
                    "ext": ext or "(none)",
                    "size": size,
                    "sha256": fhash,
                })
                if fname.lower() in CARD_FILENAMES:
                    card_paths.append(fpath)

                if fname.lower() in {".gitattributes", ".gitignore", ".ds_store"} or fname.lower() in CARD_FILENAMES:
                    continue
                if ext in {".csv", ".tsv"}:
                    info = detect_encoding_and_read_csv(fpath)
                elif ext in {".json", ".jsonl"}:
                    info = inspect_json_or_jsonl(fpath)
                elif ext == ".parquet":
                    info = inspect_parquet(fpath)
                elif ext == ".pdf":
                    info = inspect_pdf(fpath)
                else:
                    info = {"format": f"other ({ext or 'no_ext'})", "skipped": True, "record_count": 0}
                info["rel_path"] = rel
                info["size"] = size
                info["sha256"] = fhash
                data_files_info.append(info)

        card_info = extract_card_info(card_paths)
        results.append({
            "folder": folder.name,
            "files": files_info,
            "card": card_info,
            "data_files": data_files_info,
        })

    dup_hashes = {h: paths for h, paths in hash_map.items() if len(paths) > 1}
    return {"folders": results, "duplicate_file_hashes": dup_hashes}


def generate_inspection_reports(timestamp: str | None = None) -> dict[str, Any]:
    report = inspect_all()

    md_lines: list[str] = [
        "# Raw Dataset Inventory & Inspection Report",
        "",
        f"Inspected **{len(report['folders'])}** active folders inside `data/raw/` (excluding `data/raw/_excluded/`).",
        "",
        "## Cross-Folder Duplicate Files & Near-Duplicate Folders",
        "",
        "- **Exact file SHA-256 duplicates**:",
    ]
    if report["duplicate_file_hashes"]:
        for h, paths in report["duplicate_file_hashes"].items():
            md_lines.append(f"  - `{h[:16]}...`: {', '.join(f'`{p}`' for p in paths)}")
    else:
        md_lines.append("  - None found.")

    md_lines.extend([
        "- **Near-duplicate folders (by scheme slugs / record sets)**:",
        "  - `Indian Govt Schemes Data - July 2026` (`structured.csv`, 3,534 rows) has the exact same 3,534 scheme slugs as `AarogyaMitra -Rural Healthcare & AI Knowledge Base` (`structured_govt_schemes_converted.csv`, 3,534 rows), but `AarogyaMitra` is strictly more complete (1,258 more non-empty field values across benefits, eligibility, documents, application_process, state; 0 fields non-empty only in July 2026).",
        "  - `Indian Government Schemes Data - September 2026` (`aarogyamitra_govt_health_related_schemes_converted.csv`, 502 rows) is an exact 502-row health-related subset of `AarogyaMitra -Rural Healthcare & AI Knowledge Base` (502/502 identical benefits and source URLs).",
        "  - `MyScheme India 4670 Govt Welfare Schemes` (`schemes.csv`, 4,670 rows) and `indian-government-schemes-2025` (`Schemes.csv`, 4,693 rows) share 4,569 scheme slugs from MyScheme, while having 101 and 124 unique slugs respectively plus complementary fields (structured eligibility vs dates/exclusions/FAQs).",
        "",
    ])

    summary_rows: list[dict[str, Any]] = []

    for f in report["folders"]:
        fname = f["folder"]
        card = f["card"]
        meta = FOLDER_CLASSIFICATIONS.get(fname, {
            "content_guess": "other",
            "confidence": "low",
            "content_type": "other",
            "keep_for": "exclude",
            "duplicate_of": "",
            "language": "unknown",
        })

        total_records = sum(
            df.get("record_count", df.get("row_count", 0)) or 0
            for df in f["data_files"]
            if df.get("rel_path") != "rubrics.json"
        )
        # Note: for AI4Bharat IndicAlign, all 47 parquet files are Git LFS pointers (0 readable rows)
        formats = sorted({df.get("format", "unknown") for df in f["data_files"]})
        has_license = "yes" if card["license"] != "not stated" else "no"

        summary_rows.append({
            "folder": fname,
            "content_type": meta["content_type"],
            "record_count": total_records,
            "has_license": has_license,
            "license": card["license"],
            "language": meta["language"],
            "keep_for": meta["keep_for"],
            "duplicate_of": meta["duplicate_of"],
        })

        md_lines.extend([
            f"## {fname}",
            "",
            f"- **License**: `{card['license']}`",
            f"- **Stated Source**: `{card['stated_source']}`",
            f"- **Card Files**: {', '.join(f'`{c}`' for c in card['card_files']) if card['card_files'] else 'none'}",
            f"- **Description**: {card['description']}",
            f"- **Detected Formats**: {', '.join(f'`{fmt}`' for fmt in formats)}",
            f"- **Total Readable Records**: {total_records}",
            f"- **Content Guess**: `{meta['content_guess']}` (confidence: **{meta['confidence']}**)",
            f"- **Assigned `keep_for`**: `{meta['keep_for']}`" + (f" (duplicate_of: `{meta['duplicate_of']}`)" if meta["duplicate_of"] else ""),
            "",
            "### Files",
            "",
            "| Relative Path | Ext | Size (bytes) | Format | Records | Devanagari % | Indic % |",
            "|---|---|---:|---|---:|---:|---:|",
        ])

        df_by_rel = {df["rel_path"]: df for df in f["data_files"]}
        for fi in f["files"]:
            rel = fi["rel_path"]
            df = df_by_rel.get(rel)
            if df:
                fmt = df.get("format", "")
                cnt = df.get("record_count", df.get("row_count", 0))
                dev_s = f"{df.get('devanagari_share', 0.0):.2%}"
                ind_s = f"{df.get('indic_share', 0.0):.2%}"
            else:
                fmt = "metadata/card"
                cnt = "-"
                dev_s = "-"
                ind_s = "-"
            md_lines.append(f"| `{rel}` | `{fi['ext']}` | {fi['size']:,} | `{fmt}` | {cnt} | {dev_s} | {ind_s} |")

        md_lines.append("")
        md_lines.append("### Data File Schemas & Samples")
        md_lines.append("")
        shown_lfs_note = False
        for df in f["data_files"]:
            fmt = df.get("format", "")
            if "git_lfs_pointer" in fmt:
                if not shown_lfs_note:
                    md_lines.append(f"- **Git LFS Pointers**: {len(f['data_files'])} `.parquet` files are unhydrated Git LFS pointers (not downloaded locally; 0 readable rows). Example `{df['rel_path']}`:")
                    md_lines.append(f"  ```json\n  {json.dumps(df.get('samples', [])[:1], ensure_ascii=False)}\n  ```")
                    shown_lfs_note = True
                continue
            cols = df.get("header") or df.get("keys") or []
            cnt = df.get("record_count", df.get("row_count", 0))
            extra = []
            if "encoding" in df:
                extra.append(f"encoding=`{df['encoding']}`")
            if "delimiter" in df:
                extra.append(f"delimiter=`{df['delimiter']}`")
            if "schema" in df:
                extra.append(f"parquet_schema={df['schema']}")
            md_lines.append(f"- **`{df['rel_path']}`** (`{fmt}`, {cnt} records{', ' + ', '.join(extra) if extra else ''})")
            md_lines.append(f"  - Exact fields ({len(cols)}): `{json.dumps(cols, ensure_ascii=False)}`")
            for idx, s in enumerate(df.get("samples", [])[:3], 1):
                md_lines.append(f"  - Sample {idx}: `{json.dumps(s, ensure_ascii=False)}`")
        md_lines.append("")

    write_report(REPORTS_DIR / "inspection.md", "\n".join(md_lines), timestamp=timestamp)

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "folder",
            "content_type",
            "record_count",
            "has_license",
            "license",
            "language",
            "keep_for",
            "duplicate_of",
        ],
    )
    writer.writeheader()
    writer.writerows(summary_rows)
    write_report(REPORTS_DIR / "inspection_summary.csv", buf.getvalue(), timestamp=timestamp)
    return report


if __name__ == "__main__":
    generate_inspection_reports()
    print("Generated reports/inspection.md and reports/inspection_summary.csv")
