import hashlib
import re

from rag_synth.language_detection import detect_translation_language
from rag_synth.schemas import AugmentedTrainingRow, DatasetRow, SeedTaskWithContexts


ENCODING_ARTIFACTS = ("�", "ï¿½")
TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")
STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "answer",
    "because",
    "before",
    "being",
    "context",
    "could",
    "english",
    "from",
    "have",
    "into",
    "kalenjin",
    "must",
    "nandi",
    "output",
    "reference",
    "sentence",
    "should",
    "that",
    "their",
    "there",
    "these",
    "this",
    "translation",
    "with",
    "would",
}


def row_fingerprint(row: DatasetRow) -> str:
    normalized = " ".join(f"{row.prompt}\n{row.answer}".lower().split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def validate_row(row: DatasetRow) -> tuple[bool, str]:
    if len(row.prompt.split()) < 4:
        return False, "prompt_too_short"
    if len(row.answer.split()) < 12:
        return False, "answer_too_short"
    if not row.contexts:
        return False, "missing_contexts"

    context_blob = " ".join(chunk.text.lower() for chunk in row.contexts)
    answer_terms = {term.strip(".,:;!?()[]").lower() for term in row.answer.split()}
    answer_terms = {term for term in answer_terms if len(term) > 5}
    if answer_terms:
        overlap = sum(1 for term in answer_terms if term in context_blob) / len(answer_terms)
        if overlap < 0.15:
            return False, "low_context_overlap"
    return True, "ok"


def validate_and_dedupe(rows: list[DatasetRow]) -> tuple[list[DatasetRow], list[DatasetRow]]:
    seen: set[str] = set()
    accepted: list[DatasetRow] = []
    rejected: list[DatasetRow] = []

    for row in rows:
        ok, reason = validate_row(row)
        fingerprint = row_fingerprint(row)
        if fingerprint in seen:
            ok, reason = False, "duplicate"
        seen.add(fingerprint)

        if ok:
            accepted.append(row)
        else:
            row.status = "rejected"
            row.metadata["rejection_reason"] = reason
            rejected.append(row)

    return accepted, rejected


def augmented_row_fingerprint(row: AugmentedTrainingRow) -> str:
    normalized = " ".join(f"{row.instruction}\n{row.input}\n{row.output}".lower().split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def validate_seed_task_with_contexts(item: SeedTaskWithContexts) -> str | None:
    seed = item.seed
    if not seed.instruction.strip():
        return "missing_instruction"
    if seed.task_type != "explain_language_rule" and not seed.input.strip():
        return "missing_input"
    if not seed.reference_output.strip():
        return "missing_reference_output"
    if not item.contexts:
        return "missing_contexts"
    if any(_has_encoding_artifact(context.chunk.text) for context in item.contexts):
        return "context_encoding_artifact"
    if seed.task_type in {"translate_kalenjin_to_english", "translate_english_to_kalenjin"}:
        if not any(context.chunk.metadata.get("type") == "translation_pair" for context in item.contexts):
            return "missing_translation_pair_context"
        if any(
            context.chunk.metadata.get("translation_language") not in {None, "en"}
            for context in item.contexts
            if context.chunk.metadata.get("type") == "translation_pair"
        ):
            return "non_english_translation_context"
    if seed.task_type in {"define_nandi_headword", "dictionary_example_translation"}:
        if not any(context.chunk.metadata.get("type") == "dictionary_entry" for context in item.contexts):
            return "missing_dictionary_context"
    return None


def validate_augmented_row(row: AugmentedTrainingRow, seen: set[str] | None = None) -> str | None:
    if not row.output.strip():
        return "empty_output"
    if not row.contexts:
        return "missing_contexts"
    if (
        _has_encoding_artifact(row.instruction)
        or _has_encoding_artifact(row.input)
        or _has_encoding_artifact(row.output)
        or any(_has_encoding_artifact(context.text) for context in row.contexts)
    ):
        return "encoding_artifact"
    if row.augmentation_type in {"translation", "rephrase", "grammar_qa", "dictionary_qa"}:
        language, confidence, _ = detect_translation_language(row.output)
        if language == "sw" and confidence >= 0.35:
            return "swahili_leakage"
    if row.augmentation_type == "translation":
        task_type = row.metadata.get("task_type")
        if task_type == "translate_kalenjin_to_english":
            language, _, _ = detect_translation_language(row.output)
            if language == "sw":
                return "wrong_translation_language"
        if task_type == "translate_english_to_kalenjin":
            language, confidence, _ = detect_translation_language(row.output)
            if (
                row.metadata.get("generation_mode") != "deterministic"
                and language == "en"
                and confidence >= 0.6
            ):
                return "wrong_translation_direction"

    fingerprint = augmented_row_fingerprint(row)
    if seen is not None:
        if fingerprint in seen:
            return "duplicate"
        seen.add(fingerprint)

    if row.augmentation_type == "rephrase":
        reference_output = str(row.metadata.get("reference_output") or "").strip()
        if reference_output and _content_overlap(row.output, reference_output) < 0.20:
            return "low_reference_overlap"
        return None

    if row.augmentation_type not in {"translation", "dictionary_example_translation"}:
        context_blob = " ".join(context.text.lower() for context in row.contexts)
        output_terms = _content_terms(row.output)
        if output_terms:
            overlap = sum(1 for term in output_terms if term in context_blob) / len(output_terms)
            if overlap < 0.10:
                return "low_context_overlap"
    return None


def reject_augmented_row(
    item: SeedTaskWithContexts,
    augmentation_type: str,
    reason: str,
) -> AugmentedTrainingRow:
    seed = item.seed
    row = AugmentedTrainingRow(
        id=hashlib.sha1(f"{seed.id}:{augmentation_type}:{reason}".encode("utf-8")).hexdigest(),
        augmentation_type=augmentation_type,
        instruction=seed.instruction,
        input=seed.input,
        output=seed.reference_output or "",
        reasoning=f"Rejected before generation: {reason}.",
        contexts=[context.chunk for context in item.contexts],
        source_seed_id=seed.id,
        metadata={**seed.metadata, "task_type": seed.task_type, "rejection_reason": reason},
        quality_status="rejected",
    )
    return row


def _has_encoding_artifact(text: str) -> bool:
    return any(artifact in text for artifact in ENCODING_ARTIFACTS)


def _content_terms(text: str) -> set[str]:
    return {
        token.lower().strip("'")
        for token in TOKEN_RE.findall(text)
        if len(token.strip("'")) > 3 and token.lower().strip("'") not in STOPWORDS
    }


def _content_overlap(candidate: str, reference: str) -> float:
    candidate_terms = _content_terms(candidate)
    reference_terms = _content_terms(reference)
    if not candidate_terms or not reference_terms:
        return 0.0
    return len(candidate_terms & reference_terms) / len(candidate_terms | reference_terms)
