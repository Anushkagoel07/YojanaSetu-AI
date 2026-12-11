"""Shared normalization, cleaning, date parsing, URL, and reporting utilities."""
from __future__ import annotations

import html
import re
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
PREVIOUS_REPORTS_DIR = REPORTS_DIR / "previous"

PLACEHOLDER_VALUES = {
    "",
    "null",
    "none",
    "n/a",
    "#n/a",
    "na",
    "not available",
    "not applicable",
    "not specified",
    "nil",
    "-",
    "--",
    "<br>",
    "<br/>",
    "<br />",
}

SOCIAL_SHARE_RE = re.compile(
    r"(?:\bShare\s+on\b|\bshare\s+on\s+(?:facebook|twitter|whatsapp|linkedin|instagram|telegram|email|x|social(?:\s+media)?)\b)[^\n]*",
    re.IGNORECASE,
)
MENU_NOISE_RE = re.compile(
    r"(?:Skip to main content|Screen Reader Access|Home\s*[>|/]\s*Schemes|Toggle navigation|Back to Top)",
    re.IGNORECASE,
)
HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
FILLER_DOC_RE = re.compile(
    r"^(?:"
    r"(?:any\s+)?(?:other|additional)\s+(?:(?:supporting|relevant|necessary|required|prescribed)\s+)*documents?"
    r"(?:[\s,;:\-\(]+(?:if|as|when|where|specified|required|applicable|needed|demanded|prescribed|directed|per|by).*?)?"
    r"|documents?\s+(?:as|if)\s+(?:required|applicable|specified)"
    r"|etc"
    r")\.?$",
    re.IGNORECASE,
)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
INDIC_RE = re.compile(r"[\u0900-\u0D7F]")


def archive_report(path: Path, timestamp: str | None = None) -> Path | None:
    """Copy an existing report file to reports/previous/<timestamp>/ before overwriting."""
    if not path.exists():
        return None
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = PREVIOUS_REPORTS_DIR / ts
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    shutil.copy2(path, dest)
    return dest


def write_report(path: Path, content: str, timestamp: str | None = None) -> None:
    """Archive any existing report first, then write the new report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    archive_report(path, timestamp=timestamp)
    path.write_text(content, encoding="utf-8")


def is_placeholder(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return s.lower() in PLACEHOLDER_VALUES


def strip_html_and_noise(
    text: Any,
    preserve_newlines: bool = False,
    normalize_quotes: bool = True,
) -> str | None:
    """Strip HTML tags, literal escapes, menu noise, 'Share on...' widgets, and repeated whitespace."""
    if is_placeholder(text):
        return None
    s = str(text)
    s = html.unescape(s)
    # Unescape literal backslash sequences (e.g. "\\n", "\\r", "\\t", '\\"')
    s = s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", " ").replace("\\t", " ")
    s = s.replace('\\"', '"').replace("\\'", "'")
    if "<" in s and ">" in s:
        # Replace block tags with newlines before extracting text
        s = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|tr|h[1-6])>", "\n", s)
        soup = BeautifulSoup(s, "html.parser")
        s = soup.get_text(" " if not preserve_newlines else "\n")
    s = html.unescape(s)
    # Remove any stray angle-bracket tags
    s = HTML_TAG_RE.sub(" ", s)
    s = SOCIAL_SHARE_RE.sub("", s)
    s = MENU_NOISE_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    if normalize_quotes:
        s = s.replace('"', "'")
    if preserve_newlines:
        lines = [MULTISPACE_RE.sub(" ", ln).strip() for ln in s.split("\n")]
        s = "\n".join(ln for ln in lines if ln)
        s = MULTINEWLINE_RE.sub("\n\n", s).strip()
    else:
        s = re.sub(r"\s+", " ", s).strip()
    if is_placeholder(s):
        return None
    return s


def is_filler_document(item: str) -> bool:
    """Return True for non-actionable generic document items like 'Any Other Documents if required.'."""
    return bool(FILLER_DOC_RE.match(item.strip()))


def normalize_list(val: Any, drop_filler_docs: bool = False) -> list[str]:
    """Split text on newlines, semicolons, bullets, and '•', trim and drop empties."""
    if val is None:
        return []
    if isinstance(val, list):
        items: list[str] = []
        for elem in val:
            items.extend(normalize_list(elem, drop_filler_docs=drop_filler_docs))
        return items

    cleaned = strip_html_and_noise(val, preserve_newlines=True, normalize_quotes=True)
    if not cleaned:
        return []

    parts = re.split(r"[\n;•]+", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        # Strip leading bullet characters (*, -, ·, ▪, ➢) or numbered prefixes like "1. " / "1) "
        item = re.sub(r"^\s*(?:[•\-\*·▪➢►]+|\d+[\.\)])\s*", "", part).strip()
        item = MULTISPACE_RE.sub(" ", item).strip()
        if not item or is_placeholder(item):
            continue
        if drop_filler_docs and is_filler_document(item):
            continue
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T\s].*)?$")
_DMY_SLASH_RE = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})$")
_TEXT_DMY_RE = re.compile(
    r"^(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})$"
)
_TEXT_MDY_RE = re.compile(
    r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$"
)
_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def normalize_date(val: Any) -> tuple[str | None, str | None]:
    """Convert unambiguous date string to ISO YYYY-MM-DD.

    Returns (iso_date, review_reason_if_ambiguous_or_invalid).
    """
    if is_placeholder(val):
        return None, None
    s = str(val).strip()

    m = _ISO_DATE_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d"), None
        except ValueError:
            return None, f"invalid_date:{s}"

    m = _DMY_SLASH_RE.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # In India DD/MM/YYYY is standard, but if both a<=12 and b<=12 and a!=b, flag ambiguous!
        if a <= 12 and b <= 12 and a != b:
            return None, f"ambiguous_date:{s}"
        if a > 12 and b <= 12:
            d, mo = a, b
        elif b > 12 and a <= 12:
            mo, d = a, b
        elif a == b and a <= 12:
            d, mo = a, b
        else:
            return None, f"invalid_date:{s}"
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d"), None
        except ValueError:
            return None, f"invalid_date:{s}"

    m = _TEXT_DMY_RE.match(s)
    if m:
        d, mon_s, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mo = _MONTHS.get(mon_s)
        if mo:
            try:
                return datetime(y, mo, d).strftime("%Y-%m-%d"), None
            except ValueError:
                return None, f"invalid_date:{s}"

    m = _TEXT_MDY_RE.match(s)
    if m:
        mon_s, d, y = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        mo = _MONTHS.get(mon_s)
        if mo:
            try:
                return datetime(y, mo, d).strftime("%Y-%m-%d"), None
            except ValueError:
                return None, f"invalid_date:{s}"

    return None, f"ambiguous_date:{s}"


def slugify(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "scheme"


_DEDUPE_STOPWORDS_RE = re.compile(r"\b(?:pradhan\s+mantri|scheme|yojana)\b", re.IGNORECASE)


def dedupe_name_part(name: str) -> str:
    s = (name or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = _DEDUPE_STOPWORDS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def dedupe_key(name: str, level: str | None, state: str | None) -> str:
    """Build match key from normalized name + level + state."""
    name_norm = dedupe_name_part(name)
    lvl = (level or "unknown").strip().lower()
    st = (state or "all").strip().lower()
    return f"{name_norm}||{lvl}||{st}"


def is_valid_https_url(url: str | None) -> bool:
    if not url or not isinstance(url, str):
        return False
    u = url.strip()
    if not u.startswith("https://"):
        return False
    parsed = urlparse(u)
    return bool(parsed.scheme == "https" and parsed.netloc and "." in parsed.netloc)


def extract_urls(text: str | None) -> list[str]:
    if is_placeholder(text):
        return []
    found = re.findall(r"https?://[^\s,;\"'<>)\]]+", str(text))
    out: list[str] = []
    seen: set[str] = set()
    for u in found:
        u_clean = u.rstrip(".,;")
        if u_clean not in seen:
            seen.add(u_clean)
            out.append(u_clean)
    return out


def url_match_key(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return None
    if not parsed.netloc:
        return None
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/").lower()
    if not path:
        return None
    return f"{host}{path}"


def detect_language_tag(text: str) -> str:
    """Return 'en' if primarily English/Latin, else 'other' (or 'mr'/'hi' if applicable)."""
    if not text:
        return "en"
    if INDIC_RE.search(text):
        return "other"
    return "en"
