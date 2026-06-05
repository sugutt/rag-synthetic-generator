import hashlib

from rag_synth.schemas import DatasetRow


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
