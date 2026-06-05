from rag_synth.chunking import chunk_text
from rag_synth.schemas import DatasetRow
from rag_synth.validation import validate_and_dedupe


def test_chunk_text_adds_overlap_metadata():
    chunks = chunk_text(
        " ".join(f"word{i}" for i in range(30)),
        source="doc.txt",
        chunk_size=10,
        overlap=2,
    )

    assert len(chunks) == 4
    assert chunks[1].metadata["word_start"] == 8


def test_validate_and_dedupe_rejects_duplicate():
    contexts = chunk_text(
        "retrieval grounded answer context includes enough domain language for validation",
        "doc.txt",
        50,
        0,
    )
    row = DatasetRow(
        id="1",
        prompt="What does the context explain?",
        answer="The retrieval grounded answer uses enough domain language from the context for validation.",
        contexts=contexts,
        source_query_id="seed-1",
    )

    accepted, rejected = validate_and_dedupe([row, row.model_copy(deep=True)])

    assert len(accepted) == 1
    assert len(rejected) == 1
    assert rejected[0].metadata["rejection_reason"] == "duplicate"
