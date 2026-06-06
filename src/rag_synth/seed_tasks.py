import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from rag_synth.schemas import SeedTask


def build_seed_tasks(
    pairs_file: Path,
    dictionary_file: Path,
    language_rules_file: Path,
    pair_limit: int = 5_000,
    dictionary_limit: int = 2_000,
    include_reverse_translation: bool = True,
) -> list[SeedTask]:
    tasks: list[SeedTask] = []
    tasks.extend(
        _translation_tasks(
            pairs_file,
            limit=pair_limit,
            include_reverse_translation=include_reverse_translation,
        )
    )
    tasks.extend(_dictionary_tasks(dictionary_file, limit=dictionary_limit))
    tasks.extend(_language_rule_tasks(language_rules_file))
    return tasks


def _translation_tasks(
    path: Path,
    limit: int,
    include_reverse_translation: bool,
) -> list[SeedTask]:
    records = _even_sample(json.loads(path.read_text(encoding="utf-8")), limit)
    tasks: list[SeedTask] = []

    for record in records:
        kalenjin = _clean(record.get("kalenjin"))
        english = _clean(record.get("translation") or record.get("english"))
        if not kalenjin or not english:
            continue

        metadata = {
            "source_id": record.get("id"),
            "source_file": record.get("source_file"),
            "source_type": record.get("source_type"),
            "domain": record.get("domain") or "unspecified",
            "split": record.get("split"),
        }
        tasks.append(
            SeedTask(
                id=_task_id("translate_kalenjin_to_english", kalenjin, english),
                task_type="translate_kalenjin_to_english",
                instruction="Translate the Kalenjin sentence into English.",
                input=kalenjin,
                reference_output=english,
                retrieval_query=f"Translate this Kalenjin sentence to English: {kalenjin}",
                metadata=metadata,
            )
        )
        if include_reverse_translation:
            tasks.append(
                SeedTask(
                    id=_task_id("translate_english_to_kalenjin", english, kalenjin),
                    task_type="translate_english_to_kalenjin",
                    instruction="Translate the English sentence into Kalenjin.",
                    input=english,
                    reference_output=kalenjin,
                    retrieval_query=f"Translate this English sentence to Kalenjin: {english}",
                    metadata=metadata,
                )
            )

    return tasks


def _dictionary_tasks(path: Path, limit: int) -> list[SeedTask]:
    entries = _even_sample(json.loads(path.read_text(encoding="utf-8")), limit)
    tasks: list[SeedTask] = []

    for entry in entries:
        headword = _clean(entry.get("headword"))
        definition = _clean(entry.get("english_definition"))
        if not headword or not definition:
            continue

        metadata = {
            "source_file": path.name,
            "page": entry.get("page"),
            "headword": headword,
            "part_of_speech": _clean(entry.get("part_of_speech")) or None,
            "domain": "dictionary",
        }
        tasks.append(
            SeedTask(
                id=_task_id("define_nandi_headword", headword, definition),
                task_type="define_nandi_headword",
                instruction="Explain the meaning of this Nandi/Kalenjin dictionary headword in English.",
                input=headword,
                reference_output=definition,
                retrieval_query=f"What does {headword} mean in Nandi?",
                metadata=metadata,
            )
        )

        for example in (entry.get("examples") or [])[:1]:
            kalenjin = _clean(example.get("kalenjin"))
            english = _clean(example.get("english"))
            if kalenjin and english:
                tasks.append(
                    SeedTask(
                        id=_task_id("dictionary_example_translation", headword, kalenjin, english),
                        task_type="dictionary_example_translation",
                        instruction=(
                            "Translate the dictionary example into English and identify the headword it illustrates."
                        ),
                        input=kalenjin,
                        reference_output=f"{english} Headword: {headword}.",
                        retrieval_query=f"What does {headword} mean? Example: {kalenjin}",
                        metadata=metadata,
                    )
                )

    return tasks


def _language_rule_tasks(path: Path) -> list[SeedTask]:
    sections = _markdown_sections(path.read_text(encoding="utf-8"))
    tasks: list[SeedTask] = []
    for title, body in sections:
        body = body.strip()
        if not body:
            continue
        tasks.append(
            SeedTask(
                id=_task_id("explain_language_rule", title, body[:200]),
                task_type="explain_language_rule",
                instruction="Explain this Nandi/Kalenjin language rule for dataset generation.",
                input=title,
                reference_output=body,
                retrieval_query=f"Explain Kalenjin language rule: {title}",
                metadata={
                    "source_file": path.name,
                    "section": title,
                    "domain": "language_rules",
                },
            )
        )
    return tasks


def _even_sample(records: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or len(records) <= limit:
        return records
    step = len(records) / limit
    return [records[int(index * step)] for index in range(limit)]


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


def _task_id(*parts: object) -> str:
    return str(uuid5(NAMESPACE_URL, ":".join(_clean(part) for part in parts)))
