from rag_synth.config import Settings
from rag_synth.modal_client import ModalModelClient
from rag_synth.qdrant_store import QdrantStore
from rag_synth.schemas import RerankedChunk


class Retriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.modal = ModalModelClient(settings)
        self.store = QdrantStore(settings)

    def retrieve_and_rerank(self, query: str, top_k: int | None = None) -> list[RerankedChunk]:
        query_vector = self.modal.embed_texts([query])[0]
        candidates = self.store.search(
            query_vector,
            top_k=top_k or self.settings.retrieval_top_k,
        )
        if not candidates:
            return []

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
