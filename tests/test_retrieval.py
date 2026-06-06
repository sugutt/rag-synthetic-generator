from rag_synth.retrieval import dedupe_results, extract_headword_query
from rag_synth.schemas import Chunk, RetrievedChunk


def test_extract_headword_query():
    assert extract_headword_query("What does aba mean in Nandi?") == "aba"
    assert extract_headword_query("meaning of chepkoech") == "chepkoech"
    assert extract_headword_query("Define kip-foo") == "kip-foo"


def test_dedupe_results():
    chunk = Chunk(id="1", text="text", source="source")
    results = [
        RetrievedChunk(chunk=chunk, score=1.0),
        RetrievedChunk(chunk=chunk, score=0.5),
    ]

    assert dedupe_results(results) == [results[0]]
