import json
from collections.abc import Iterable
from typing import TYPE_CHECKING

from rag_synth.augmentation_templates import (
    DEEPSEEK_AUGMENTATION_TYPES,
    build_deepseek_prompt,
    build_deterministic_row,
    row_from_deepseek_payload,
)
from rag_synth.schemas import AugmentedTrainingRow, SeedTaskWithContexts
from rag_synth.validation import reject_augmented_row, validate_seed_task_with_contexts

if TYPE_CHECKING:
    from rag_synth.deepseek import DeepSeekGenerator

DEFAULT_TASK_AUGMENTATIONS = {
    "translate_kalenjin_to_english": ["translation", "rephrase"],
    "translate_english_to_kalenjin": ["translation"],
    "define_nandi_headword": ["dictionary_qa"],
    "dictionary_example_translation": ["dictionary_example_translation"],
    "explain_language_rule": ["grammar_qa", "bullets", "brief_reasoning"],
}

DETERMINISTIC_AUGMENTATION_TYPES = {
    "translation",
    "dictionary_qa",
    "dictionary_example_translation",
    "brief_reasoning",
}


class AugmentationEngine:
    def __init__(
        self,
        deepseek: "DeepSeekGenerator | None" = None,
        allow_deepseek: bool = True,
        deepseek_only: bool = False,
        augmentation_types: set[str] | None = None,
    ):
        self.deepseek = deepseek
        self.allow_deepseek = allow_deepseek
        self.deepseek_only = deepseek_only
        self.augmentation_types = augmentation_types

    def generate(self, item: SeedTaskWithContexts) -> Iterable[AugmentedTrainingRow]:
        precheck = validate_seed_task_with_contexts(item)
        if precheck is not None:
            yield reject_augmented_row(item, "pre_generation", precheck)
            return

        for augmentation_type in augmentation_types_for_task(item.seed.task_type):
            if self.augmentation_types and augmentation_type not in self.augmentation_types:
                continue
            if self.deepseek_only or augmentation_type in DEEPSEEK_AUGMENTATION_TYPES:
                if not self.allow_deepseek or self.deepseek is None:
                    continue
                yield self._generate_deepseek(item, augmentation_type)
            elif augmentation_type in DETERMINISTIC_AUGMENTATION_TYPES:
                yield build_deterministic_row(item, augmentation_type)

    def _generate_deepseek(
        self,
        item: SeedTaskWithContexts,
        augmentation_type: str,
    ) -> AugmentedTrainingRow:
        prompt = build_deepseek_prompt(item, augmentation_type)
        try:
            payload = self.deepseek.complete_json(prompt)
        except Exception as exc:
            reason = f"deepseek_generation_failed:{type(exc).__name__}"
            row = reject_augmented_row(item, augmentation_type, reason)
            row.reasoning = f"Rejected during DeepSeek generation: {reason}."
            return row
        if isinstance(payload, str):
            payload = json.loads(payload)
        return row_from_deepseek_payload(item, augmentation_type, payload)


def augmentation_types_for_task(task_type: str) -> list[str]:
    return DEFAULT_TASK_AUGMENTATIONS.get(task_type, ["brief_reasoning"])
