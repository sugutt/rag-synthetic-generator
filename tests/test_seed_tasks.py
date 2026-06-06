import json
from pathlib import Path

from rag_synth.seed_tasks import build_seed_tasks


def test_build_seed_tasks(tmp_path: Path):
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
                    "english_definition": "father.",
                    "examples": [{"kalenjin": "Nyonei aba.", "english": "Father is coming."}],
                }
            ]
        ),
        encoding="utf-8",
    )
    rules.write_text("# Rules\n\n## Syntax\n\nVerb often comes first.", encoding="utf-8")

    tasks = build_seed_tasks(pairs, dictionary, rules)

    assert {task.task_type for task in tasks} == {
        "translate_kalenjin_to_english",
        "translate_english_to_kalenjin",
        "define_nandi_headword",
        "dictionary_example_translation",
        "explain_language_rule",
    }
