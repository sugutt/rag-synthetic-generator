import re

from rag_synth.config import Settings
from rag_synth.modal_client import ModalModelClient
from rag_synth.qdrant_store import QdrantStore
from rag_synth.schemas import RetrievedChunk, RerankedChunk

HEADWORD_PATTERNS = [
    re.compile(r"\bwhat\s+does\s+([A-Za-z][A-Za-z'_-]*)\s+mean\b", re.IGNORECASE),
    re.compile(r"\bmeaning\s+of\s+([A-Za-z][A-Za-z'_-]*)\b", re.IGNORECASE),
    re.compile(r"\bdefine\s+([A-Za-z][A-Za-z'_-]*)\b", re.IGNORECASE),
]


class Retriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.modal = ModalModelClient(settings)
        self.store = QdrantStore(settings)

    def retrieve_and_rerank(self, query: str, top_k: int | None = None) -> list[RerankedChunk]:
        candidates = self.hybrid_retrieve(query, top_k=top_k or self.settings.retrieval_top_k)
        if not candidates:
            return []

        return self.rerank(query, candidates)

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict[str, str] | None = None,
        include_exact: bool = True,
    ) -> list[RetrievedChunk]:
        limit = top_k or self.settings.retrieval_top_k
        results: list[RetrievedChunk] = []

        if include_exact:
            headword = extract_headword_query(query)
            if headword:
                results.extend(
                    self.store.scroll_by_metadata(
                        {"type": "dictionary_entry", "headword": headword},
                        limit=5,
                    )
                )

        inferred_filter = dict(metadata_filter or {})
        if not inferred_filter:
            lowered = query.lower()
            if any(term in lowered for term in ["grammar", "word order", "article", "tone"]):
                inferred_filter["type"] = "language_rules"

        query_vector = self.modal.embed_texts([query])[0]
        semantic_results = self.store.search(
            query_vector,
            top_k=limit,
            metadata_filter=inferred_filter or None,
        )
        results.extend(semantic_results)
        return dedupe_results(results)[:limit]

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RerankedChunk]:
        scores = self.modal.rerank_pairs(query, [candidate.chunk.text for candidate in candidates])
        reranked = [
            RerankedChunk(
                chunk=candidate.chunk,
                retrieval_score=candidate.score,
                rerank_score=float(score),
            )
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        return sorted(reranked, key=lambda item: item.rerank_score, reverse=True)


def extract_headword_query(query: str) -> str | None:
    for pattern in HEADWORD_PATTERNS:
        match = pattern.search(query)
        if match:
            return match.group(1).strip().lower()
    return None


def dedupe_results(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    deduped: list[RetrievedChunk] = []
    for result in results:
        if result.chunk.id in seen:
            continue
        seen.add(result.chunk.id)
        deduped.append(result)
    return deduped
