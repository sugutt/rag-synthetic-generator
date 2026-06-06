import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from rag_synth.schemas import Chunk


def build_knowledge_chunks(
    pairs_file: Path,
    dictionary_file: Path,
    language_rules_file: Path,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    chunks.extend(_translation_pair_chunks(pairs_file))
    chunks.extend(_dictionary_entry_chunks(dictionary_file))
    chunks.extend(_language_rule_chunks(language_rules_file))
    return chunks


def _translation_pair_chunks(path: Path) -> list[Chunk]:
    records = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for index, record in enumerate(records):
        kalenjin = _clean(record.get("kalenjin"))
        english = _clean(record.get("translation") or record.get("english"))
        if not kalenjin or not english:
            continue

        domain = _clean(record.get("domain")) or "unspecified"
        text = (
            f"Type: translation_pair\n"
            f"Domain: {domain}\n"
            f"Kalenjin: {kalenjin}\n"
            f"English: {english}"
        )
        source = f"{record.get('source_file', path.name)}:{record.get('row_index', index)}"
        chunks.append(
            Chunk(
                id=_chunk_id("translation_pair", source, kalenjin, english),
                text=text,
                source=source,
                metadata={
                    "type": "translation_pair",
                    "domain": domain,
                    "split": record.get("split"),
                    "source_file": record.get("source_file"),
                    "source_type": record.get("source_type"),
                    "source_id": record.get("id"),
                    "translation_language": record.get("translation_language", "en"),
                    "translation_language_confidence": record.get(
                        "translation_language_confidence"
                    ),
                    "kalenjin": kalenjin,
                    "english": english,
                },
            )
        )
    return chunks


def _dictionary_entry_chunks(path: Path) -> list[Chunk]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for index, entry in enumerate(entries):
        headword = _clean(entry.get("headword"))
        definition = _clean(entry.get("english_definition"))
        if not headword and not definition:
            continue

        examples = entry.get("examples") or []
        example_lines = []
        for example in examples[:3]:
            kalenjin = _clean(example.get("kalenjin"))
            english = _clean(example.get("english"))
            if kalenjin or english:
                example_lines.append(f"- Kalenjin: {kalenjin}\n  English: {english}")

        text = "\n".join(
            part
            for part in [
                "Type: dictionary_entry",
                f"Headword: {headword}",
                f"Part of speech: {_clean(entry.get('part_of_speech')) or 'unspecified'}",
                f"Pronunciation: {_clean(entry.get('pronunciation')) or 'unspecified'}",
                f"English definition: {definition}",
                "Examples:\n" + "\n".join(example_lines) if example_lines else "",
            ]
            if part
        )
        source = f"{path.name}:page-{entry.get('page', 'unknown')}:entry-{index}"
        chunks.append(
            Chunk(
                id=_chunk_id("dictionary_entry", source, headword, definition),
                text=text,
                source=source,
                metadata={
                    "type": "dictionary_entry",
                    "domain": "dictionary",
                    "headword": headword,
                    "part_of_speech": _clean(entry.get("part_of_speech")) or None,
                    "page": entry.get("page"),
                    "source_file": path.name,
                },
            )
        )
    return chunks


def _language_rule_chunks(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    sections = _markdown_sections(text)
    chunks: list[Chunk] = []
    for index, (title, body) in enumerate(sections):
        body = body.strip()
        if not body:
            continue
        chunk_text = f"Type: language_rules\nSection: {title}\n{body}"
        source = f"{path.name}:section-{index}:{title}"
        chunks.append(
            Chunk(
                id=_chunk_id("language_rules", source, title, body[:200]),
                text=chunk_text,
                source=source,
                metadata={
                    "type": "language_rules",
                    "domain": "language_rules",
                    "section": title,
                    "source_file": path.name,
                },
            )
        )
    return chunks


def _markdown_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((current_title, "\n".join(current_lines)))
            current_title = line.removeprefix("## ").strip()
            current_lines = []
        elif not line.startswith("# "):
            current_lines.append(line)

    sections.append((current_title, "\n".join(current_lines)))
    return sections


def _clean(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _chunk_id(*parts: object) -> str:
    return str(uuid5(NAMESPACE_URL, ":".join(_clean(part) for part in parts)))
