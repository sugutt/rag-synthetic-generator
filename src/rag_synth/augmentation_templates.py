import json
from uuid import NAMESPACE_URL, uuid5

from rag_synth.schemas import AugmentedTrainingRow, Chunk, SeedTaskWithContexts


DEEPSEEK_AUGMENTATION_TYPES = {
    "grammar_qa",
    "rephrase",
    "bullets",
    "retrieval",
    "comparison",
    "brief_reasoning",
}


def build_deterministic_row(
    item: SeedTaskWithContexts,
    augmentation_type: str,
) -> AugmentedTrainingRow:
    seed = item.seed
    contexts = _context_chunks(item)

    if augmentation_type == "translation":
        reasoning = "The output is the reference translation from the aligned source pair."
        instruction = seed.instruction
        output = seed.reference_output
    elif augmentation_type == "dictionary_qa":
        reasoning = "The output is grounded in the dictionary entry retrieved for this seed."
        instruction = seed.instruction
        output = seed.reference_output
    elif augmentation_type == "dictionary_example_translation":
        reasoning = "The output follows the dictionary example and identifies the illustrated headword."
        instruction = seed.instruction
        output = seed.reference_output
    elif augmentation_type == "brief_reasoning":
        reasoning = "The contexts provide the grounding needed to answer this seed task."
        instruction = f"Briefly justify the answer to this task: {seed.instruction}"
        output = seed.reference_output or "The answer must be grounded in the attached contexts."
    else:
        raise ValueError(f"Unsupported deterministic augmentation type: {augmentation_type}")

    return AugmentedTrainingRow(
        id=_row_id(seed.id, augmentation_type, seed.input, output),
        augmentation_type=augmentation_type,
        instruction=instruction,
        input=seed.input,
        output=output,
        reasoning=reasoning,
        contexts=contexts,
        source_seed_id=seed.id,
        metadata={
            **seed.metadata,
            "task_type": seed.task_type,
            "reference_output": seed.reference_output,
            "generation_mode": "deterministic",
        },
    )


def build_deepseek_prompt(item: SeedTaskWithContexts, augmentation_type: str) -> str:
    seed = item.seed
    context_text = "\n\n".join(
        f"[context_{index + 1} source={context.chunk.source}]\n{context.chunk.text}"
        for index, context in enumerate(item.contexts)
    )
    task_guidance = _augmentation_guidance(seed.task_type, augmentation_type)
    return (
        "Create one high-quality supervised fine-tuning row for a Kalenjin/Nandi "
        "language assistant. Use only the supplied seed and contexts. Return JSON "
        "with exactly these keys: instruction, input, output, reasoning, metadata. "
        "The reasoning must be brief and describe the grounding, not hidden chain-of-thought. "
        "Do not invent Kalenjin forms that are not supported by the contexts. "
        "If the task asks for a rewrite, preserve the meaning exactly.\n\n"
        f"AUGMENTATION TYPE:\n{augmentation_type}\n\n"
        f"TASK GUIDANCE:\n{task_guidance}\n\n"
        f"SEED TASK:\n{json.dumps(seed.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        f"CONTEXTS:\n{context_text}"
    )


def row_from_deepseek_payload(
    item: SeedTaskWithContexts,
    augmentation_type: str,
    payload: dict,
) -> AugmentedTrainingRow:
    seed = item.seed
    instruction = str(payload.get("instruction") or seed.instruction).strip()
    input_text = str(payload.get("input") if payload.get("input") is not None else seed.input).strip()
    output = str(payload.get("output") or "").strip()
    reasoning = str(payload.get("reasoning") or "").strip()
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    return AugmentedTrainingRow(
        id=_row_id(seed.id, augmentation_type, input_text, output),
        augmentation_type=augmentation_type,
        instruction=instruction,
        input=input_text,
        output=output,
        reasoning=reasoning,
        contexts=_context_chunks(item),
        source_seed_id=seed.id,
        metadata={
            **seed.metadata,
            **metadata,
            "task_type": seed.task_type,
            "reference_output": seed.reference_output,
            "generation_mode": "deepseek",
        },
    )


def _context_chunks(item: SeedTaskWithContexts) -> list[Chunk]:
    return [context.chunk for context in item.contexts]


def _augmentation_guidance(task_type: str, augmentation_type: str) -> str:
    if augmentation_type == "rephrase" and task_type == "translate_kalenjin_to_english":
        return (
            "Create an English paraphrase of the seed reference_output. "
            "Set input to the original Kalenjin sentence. Set output to a fluent English rewrite "
            "with the same meaning as reference_output. Do not output a new Kalenjin sentence."
        )
    if augmentation_type == "rephrase":
        return (
            "Rewrite the seed reference_output while preserving the same meaning. "
            "Do not change translation direction."
        )
    if augmentation_type == "grammar_qa":
        return "Create a grammar or usage QA row grounded in the language-rule contexts."
    if augmentation_type == "bullets":
        return "Extract concise bullet-style facts from the contexts."
    if augmentation_type == "retrieval":
        return "Create a row where the output identifies the best supporting context."
    if augmentation_type == "comparison":
        return "Compare two grounded examples or forms from the supplied contexts."
    return "Create a concise grounded row for the requested augmentation type."


def _row_id(*parts: object) -> str:
    normalized = ":".join(" ".join(str(part).strip().split()) for part in parts)
    return str(uuid5(NAMESPACE_URL, normalized))
