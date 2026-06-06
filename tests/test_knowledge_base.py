import json
from pathlib import Path

from rag_synth.knowledge_base import build_knowledge_chunks


def test_build_knowledge_chunks(tmp_path: Path):
    pairs = tmp_path / "pairs.json"
    dictionary = tmp_path / "dictionary.json"
    rules = tmp_path / "language_rules.md"

    pairs.write_text(
        json.dumps(
            [
                {
                    "id": "pair-1",
                    "kalenjin": "Chamgei",
                    "translation": "Hello",
                    "domain": "Everyday",
                    "translation_language": "en",
                }
            ]
        ),
        encoding="utf-8",
    )
    dictionary.write_text(
        json.dumps(
            [
                {
                    "page": "1",
                    "headword": "aba",
                    "part_of_speech": "n.",
                    "pronunciation": "/_apa/",
                    "english_definition": "father.",
                    "examples": [{"kalenjin": "Nyonei aba.", "english": "Father is coming."}],
                }
            ]
        ),
        encoding="utf-8",
    )
    rules.write_text("# Rules\n\n## Syntax\n\nVerb often comes first.", encoding="utf-8")

    chunks = build_knowledge_chunks(pairs, dictionary, rules)

    assert len(chunks) == 3
    assert {chunk.metadata["type"] for chunk in chunks} == {
        "translation_pair",
        "dictionary_entry",
        "language_rules",
    }
