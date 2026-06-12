from rag_synth.augmentation import AugmentationEngine, augmentation_types_for_task
from rag_synth.augmentation_templates import build_deepseek_prompt, build_deterministic_row
from rag_synth.schemas import Chunk, ContextAttachment, SeedTask, SeedTaskWithContexts
from rag_synth.validation import validate_augmented_row, validate_seed_task_with_contexts


def _item(task_type: str = "translate_kalenjin_to_english") -> SeedTaskWithContexts:
    seed = SeedTask(
        id="seed-1",
        task_type=task_type,
        instruction="Translate the Kalenjin sentence into English.",
        input="Chamgei",
        reference_output="Hello there friend.",
        retrieval_query="Translate Chamgei",
        metadata={"domain": "Everyday"},
    )
    chunk = Chunk(
        id="chunk-1",
        text="Type: translation_pair\nDomain: Everyday\nKalenjin: Chamgei\nEnglish: Hello there friend.",
        source="test",
        metadata={"type": "translation_pair", "domain": "Everyday", "translation_language": "en"},
    )
    return SeedTaskWithContexts(seed=seed, contexts=[ContextAttachment(chunk=chunk)])


def test_smart_switch_maps_task_types():
    assert "translation" in augmentation_types_for_task("translate_kalenjin_to_english")
    assert augmentation_types_for_task("define_nandi_headword") == ["dictionary_qa"]
    assert "grammar_qa" in augmentation_types_for_task("explain_language_rule")


def test_deterministic_translation_row():
    row = build_deterministic_row(_item(), "translation")

    assert row.augmentation_type == "translation"
    assert row.output == "Hello there friend."
    assert row.contexts
    assert row.metadata["reference_output"] == "Hello there friend."


def test_deepseek_prompt_includes_contexts():
    prompt = build_deepseek_prompt(_item(), "rephrase")

    assert "AUGMENTATION TYPE" in prompt
    assert "rephrase" in prompt
    assert "Do not output a new Kalenjin sentence" in prompt
    assert "Chamgei" in prompt
    assert "CONTEXTS" in prompt


def test_engine_no_deepseek_skips_deepseek_rows():
    rows = list(AugmentationEngine(allow_deepseek=False).generate(_item()))

    assert [row.augmentation_type for row in rows] == ["translation"]


def test_engine_rejects_deepseek_failures_without_crashing():
    class FailingDeepSeek:
        def complete_json(self, prompt: str) -> dict:
            raise TimeoutError("timed out")

    rows = list(
        AugmentationEngine(
            deepseek=FailingDeepSeek(),
            augmentation_types={"rephrase"},
        ).generate(_item())
    )

    assert len(rows) == 1
    assert rows[0].quality_status == "rejected"
    assert rows[0].augmentation_type == "rephrase"
    assert rows[0].metadata["rejection_reason"] == "deepseek_generation_failed:TimeoutError"


def test_pre_generation_rejects_encoding_artifact():
    item = _item()
    item.contexts[0].chunk.text = "bad � context"

    assert validate_seed_task_with_contexts(item) == "context_encoding_artifact"


def test_post_generation_rejects_swahili_output():
    row = build_deterministic_row(_item(), "translation")
    row.output = "kwa nini watu wanafanya hivi"

    assert validate_augmented_row(row) == "swahili_leakage"


def test_post_generation_rejects_input_encoding_artifact():
    row = build_deterministic_row(_item(), "translation")
    row.input = "bad � input"

    assert validate_augmented_row(row) == "encoding_artifact"


def test_rephrase_uses_reference_overlap_instead_of_context_overlap():
    row = build_deterministic_row(_item(), "translation")
    row.augmentation_type = "rephrase"
    row.output = "Hello there, friend."
    row.contexts[0].text = "Context text with no shared content words."

    assert validate_augmented_row(row) is None


def test_rephrase_rejects_unrelated_output():
    row = build_deterministic_row(_item(), "translation")
    row.augmentation_type = "rephrase"
    row.output = "Potato farming requires approved herbicides."

    assert validate_augmented_row(row) == "low_reference_overlap"
