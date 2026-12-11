"""Cross-lingual Marathi/English -> English scheme retriever over data/merged/schemes.jsonl.

Uses intfloat/multilingual-e5-small + numpy cosine similarity (cached on disk),
plus Devanagari-to-English alias/transliteration expansion and stopword-filtered
scheme-name matching.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
SCHEMES_PATH = ROOT / "data" / "merged" / "schemes.jsonl"
INDEX_EMB_PATH = ROOT / "models" / "scheme_embeddings.npy"
INDEX_META_PATH = ROOT / "models" / "scheme_index_ids.json"
EMBED_MODEL = "intfloat/multilingual-e5-small"

STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will",
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "under",
    "from", "with", "about", "get", "give", "tell", "me", "my", "i", "am",
    "scheme", "schemes", "yojana", "yojna", "benefit", "benefits", "eligible",
    "eligibility", "document", "documents", "required", "apply", "application",
    "details", "information", "please", "farmer", "farmers", "student", "students",
    "women", "woman", "pension", "loan", "scholarship", "helpline", "number",
    "kya", "hai", "hain", "kaun", "kaunsi", "kiske", "liye", "kaise", "milta",
    "kay", "aahe", "aahet", "kontya", "konti", "sathi", "kase", "yojanaen",
}

# Common Marathi/Hindi welfare scheme phrases -> English/Romanized query bridge
DEVANAGARI_ALIASES: list[tuple[str, str]] = [
    ("पीएम किसान", "pm kisan samman nidhi"),
    ("पी एम किसान", "pm kisan samman nidhi"),
    ("पंतप्रधान किसान", "pm kisan samman nidhi"),
    ("किसान सन्मान निधी", "kisan samman nidhi"),
    ("किसान सम्मान निधि", "kisan samman nidhi"),
    ("किसानों", "farmer kisan agriculture"),
    ("किसान", "farmer kisan"),
    ("कृषि", "agriculture farming kisan"),
    ("आयुष्मान भारत", "ayushman bharat pm-jay"),
    ("प्रधानमंत्री आवास योजना ग्रामीण", "pradhan mantri awas yojana gramin pmay-g"),
    ("प्रधानमंत्री आवास", "pradhan mantri awas yojana pmay"),
    ("पंतप्रधान आवास", "pradhan mantri awas yojana pmay"),
    ("आवास", "awas housing"),
    ("सुकन्या समृद्धी", "sukanya samriddhi"),
    ("सुकन्या समृद्धि", "sukanya samriddhi"),
    ("मातृ वंदना", "matru vandana pmmvy"),
    ("पीएम मातृ वंदना", "pradhan mantri matru vandana pmmvy"),
    ("मुद्रा", "mudra loan yojana"),
    ("अटल पेन्शन", "atal pension apy"),
    ("अटल पेंशन", "atal pension apy"),
    ("लाडकी बहीण", "ladli behna"),
    ("लाडली बहना", "ladli behna"),
    ("फसल बीमा", "fasal bima pmfby"),
    ("पीक विमा", "fasal bima pmfby"),
    ("विश्वकर्मा", "pm vishwakarma"),
    ("कौशल विकास", "kaushal vikas pmkvy"),
    ("जन धन", "jan dhan pmjdy"),
    ("उज्ज्वला", "ujjwala"),
    ("स्वनिधी", "svanidhi"),
    ("स्वनिधि", "svanidhi"),
    ("ग्रामीण", "gramin rural"),
    ("शहरी", "urban"),
    ("विधवा", "widow pension"),
    ("पेन्शन", "pension"),
    ("पेंशन", "pension"),
    ("शेतकरी", "farmer kisan agriculture"),
    ("शेतकऱ्यांसाठी", "farmer kisan agriculture"),
    ("महिलाओं", "women mahila"),
    ("महिला", "women mahila"),
    ("छात्रवृत्ति", "scholarship student"),
    ("छात्रों", "student scholarship"),
    ("छात्र", "student scholarship"),
    ("विद्यार्थी", "student scholarship"),
    ("शिष्यवृत्ती", "scholarship"),
    ("स्वास्थ्य", "health insurance"),
    ("बीमा", "insurance"),
    ("ऋण", "loan credit"),
    ("कर्ज", "loan credit"),
    ("रोजगार", "employment"),
    ("दिव्यांग", "disability divyang"),
    ("वरिष्ठ नागरिक", "senior citizen old age"),
    ("ओडिशा", "odisha"),
    ("महाराष्ट्र", "maharashtra"),
]

# Lightweight Devanagari -> ASCII phonetic transliteration for scheme-name matching
_DEVA_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}
_DEVA_VOWEL = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
    "ं": "n", "ः": "h", "ँ": "n", "्": "",
}


def _devanagari_to_latin(text: str) -> str:
    out: list[str] = []
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch in _DEVA_CONS:
            out.append(_DEVA_CONS[ch])
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt not in _DEVA_VOWEL and nxt != "्":
                out.append("a")
        elif ch in _DEVA_VOWEL:
            out.append(_DEVA_VOWEL[ch])
        else:
            out.append(ch)
    return "".join(out)


def _expand_query(query: str) -> tuple[str, list[str]]:
    """Expand Marathi/English query with Devanagari aliases and extract high-signal name tokens."""
    extra_parts: list[str] = []
    for mr_phrase, en_equiv in DEVANAGARI_ALIASES:
        if mr_phrase in query:
            extra_parts.append(en_equiv)

    expanded = f"{query} {' '.join(extra_parts)}".strip() if extra_parts else query

    # Extract informative ASCII tokens/acronyms (ignore stopwords)
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", expanded.lower())
    # Also include Devanagari words transliterated to approximate Latin
    deva_words = re.findall(r"[\u0900-\u097F]{3,}", query)
    for dw in deva_words:
        trans = re.sub(r"[^a-z]", "", _devanagari_to_latin(dw).lower())
        if len(trans) >= 4:
            raw_tokens.append(trans)

    key_tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) < 3:
            continue
        if tok not in seen:
            seen.add(tok)
            key_tokens.append(tok)
    return expanded, key_tokens


def _scheme_passage(s: dict[str, Any]) -> str:
    state_str = s.get("state") or ("Central / All India" if s.get("level") == "central" else "")
    cat = s.get("category") or ""
    summary = (s.get("summary") or "")[:320]
    benefits = (s.get("benefits") or "")[:180]
    return f"passage: {s['name']} | {cat} | {state_str} | {summary} | {benefits}"


class SchemeRetriever:
    def __init__(
        self,
        schemes_path: Path = SCHEMES_PATH,
        embed_model: str = EMBED_MODEL,
        device: str | None = None,
        offline: bool = False,
    ) -> None:
        self.schemes_path = schemes_path
        self.embed_model_name = embed_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.offline = offline

        self.schemes: list[dict[str, Any]] = [
            json.loads(ln) for ln in self.schemes_path.open("r", encoding="utf-8")
        ]
        self.by_id = {s["id"]: s for s in self.schemes}
        self._name_norms = [
            re.sub(r"[^a-z0-9\s-]", " ", s["name"].lower()) for s in self.schemes
        ]
        self.model: SentenceTransformer | None = None
        self.embeddings: np.ndarray | None = None

    def _ensure_index(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(
                self.embed_model_name,
                device=self.device,
                local_files_only=self.offline,
            )
        if self.embeddings is not None:
            return

        ids_current = [s["id"] for s in self.schemes]
        if INDEX_EMB_PATH.exists() and INDEX_META_PATH.exists():
            saved_ids = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
            if saved_ids == ids_current:
                self.embeddings = np.load(INDEX_EMB_PATH)
                return

        passages = [_scheme_passage(s) for s in self.schemes]
        embs = self.model.encode(
            passages,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        self.embeddings = np.asarray(embs, dtype=np.float32)
        INDEX_EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(INDEX_EMB_PATH, self.embeddings)
        INDEX_META_PATH.write_text(json.dumps(ids_current), encoding="utf-8")

    def search(self, query: str, top_k: int = 3) -> list[tuple[dict[str, Any], float]]:
        self._ensure_index()
        assert self.model is not None and self.embeddings is not None

        expanded_query, key_tokens = _expand_query(query)
        q_emb = self.model.encode(
            [f"query: {expanded_query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_emb[0], dtype=np.float32)
        scores = (self.embeddings @ q_vec).copy()

        # Exact/hyphenated acronym + stopword-filtered scheme-name match boost
        if key_tokens:
            for idx, name_norm in enumerate(self._name_norms):
                name_compact = name_norm.replace("-", " ")
                name_words = set(name_compact.split())
                matched = 0
                exact_hyphen_hit = False
                for tok in key_tokens:
                    if "-" in tok and tok in name_norm:
                        exact_hyphen_hit = True
                        matched += 2
                    elif tok in name_words:
                        matched += 1
                    elif len(tok) >= 5 and tok in name_compact:
                        matched += 1
                    elif len(tok) >= 5:
                        # Fuzzy match for Romanized typos (e.g. suknaya -> sukanya, samridhi -> samriddhi)
                        if any(
                            len(nw) >= 5 and SequenceMatcher(None, tok, nw).ratio() >= 0.80
                            for nw in name_words
                        ):
                            matched += 1
                if exact_hyphen_hit:
                    scores[idx] += 0.18
                if matched:
                    # Reward fraction of query scheme tokens matched in scheme name
                    scores[idx] += min(0.22, 0.07 * matched)

        top_idx = np.argpartition(-scores, kth=min(top_k, len(scores) - 1))[:top_k]
        top_sorted = top_idx[np.argsort(-scores[top_idx])]
        return [(self.schemes[int(i)], float(scores[int(i)])) for i in top_sorted]


if __name__ == "__main__":
    ret = SchemeRetriever(device="cpu", offline=True)
    test_qs = [
        "पीएम किसान योजनेतून शेतकऱ्यांना किती पैसे मिळतात?",
        "What benefits do farmers get under PM-KISAN?",
        "सुकन्या समृद्धी योजनेसाठी अर्ज कसा करायचा?",
        "आयुष्मान भारत PM-JAY योजनेसाठी कोण पात्र आहे?",
        "प्रधानमंत्री आवास योजना ग्रामीणसाठी कोणती कागदपत्रे लागतात?",
        "मातृ वंदना योजनेचे लाभ काय आहेत?",
        "मुद्रा कर्ज योजनेत किती कर्ज मिळते?",
        "अटल पेन्शन योजनेसाठी वयाची अट काय आहे?",
        "ओडिशाच्या KALIA योजनेबद्दल थोडक्यात माहिती सांगा.",
    ]
    for q in test_qs:
        hits = ret.search(q, top_k=3)
        print(f"Q: {q}\n  -> #1: {hits[0][0]['id']} | {hits[0][0]['name']} ({hits[0][1]:.3f})")
