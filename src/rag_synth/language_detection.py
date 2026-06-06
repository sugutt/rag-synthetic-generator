import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ENGLISH_WORDS = {
    "a",
    "about",
    "after",
    "all",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "like",
    "make",
    "many",
    "may",
    "not",
    "of",
    "on",
    "or",
    "our",
    "she",
    "should",
    "some",
    "that",
    "the",
    "their",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "would",
    "you",
    "your",
}

SWAHILI_WORDS = {
    "akiwa",
    "ama",
    "ambayo",
    "ambaye",
    "baada",
    "bado",
    "basi",
    "bila",
    "cha",
    "chini",
    "gani",
    "hadi",
    "hapo",
    "hata",
    "hii",
    "hivyo",
    "huko",
    "huo",
    "ili",
    "ina",
    "katika",
    "kati",
    "kila",
    "kisha",
    "kitu",
    "kwa",
    "kwamba",
    "kwani",
    "la",
    "lakini",
    "mara",
    "mimi",
    "moja",
    "muda",
    "mwenye",
    "na",
    "nani",
    "naye",
    "ndani",
    "ndiyo",
    "ni",
    "nini",
    "nyingi",
    "pamoja",
    "pia",
    "sana",
    "sasa",
    "siku",
    "tu",
    "wa",
    "wake",
    "wakati",
    "wako",
    "wali",
    "wao",
    "watu",
    "ya",
    "yake",
    "yangu",
    "zao",
}

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")


def detect_translation_language(text: str) -> tuple[str, float, dict[str, int]]:
    tokens = [token.lower().strip("'") for token in TOKEN_RE.findall(text)]
    tokens = [token for token in tokens if token]
    if not tokens:
        return "unknown", 0.0, {"english_hits": 0, "swahili_hits": 0, "token_count": 0}

    english_hits = sum(1 for token in tokens if token in ENGLISH_WORDS)
    swahili_hits = sum(1 for token in tokens if token in SWAHILI_WORDS)
    token_count = len(tokens)
    signals = {
        "english_hits": english_hits,
        "swahili_hits": swahili_hits,
        "token_count": token_count,
    }

    if english_hits == 0 and swahili_hits == 0:
        return "unknown", 0.0, signals

    total_hits = english_hits + swahili_hits
    margin = abs(english_hits - swahili_hits)
    confidence = margin / total_hits if total_hits else 0.0

    if confidence < 0.35:
        return "mixed", confidence, signals
    if english_hits > swahili_hits:
        return "en", confidence, signals
    return "sw", confidence, signals


def relabel_translation_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    summary: Counter = Counter()
    output: list[dict[str, Any]] = []

    for record in records:
        updated = dict(record)
        translation = str(updated.get("english") or updated.get("translation") or "").strip()
        language, confidence, signals = detect_translation_language(translation)
        updated["translation"] = translation
        updated["translation_language"] = language
        updated["translation_language_confidence"] = round(confidence, 4)
        updated.setdefault("metadata", {})["translation_language_signals"] = signals
        updated.setdefault("metadata", {})["original_translation_label"] = "english"
        output.append(updated)
        summary[language] += 1

    return output, summary


def relabel_translation_file(input_path: Path, output_path: Path) -> Counter:
    records = json.loads(input_path.read_text(encoding="utf-8"))
    relabelled, summary = relabel_translation_records(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(relabelled, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
