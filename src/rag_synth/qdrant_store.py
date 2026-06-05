from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from rag_synth.config import Settings
from rag_synth.schemas import Chunk, RetrievedChunk


class QdrantStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    def ensure_collection(self) -> None:
        existing = [collection.name for collection in self.client.get_collections().collections]
        if self.settings.qdrant_collection in existing:
            return
        self.client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config=VectorParams(size=self.settings.embedding_dim, distance=Distance.COSINE),
        )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.settings.qdrant_collection, points=points)

    def search(
        self,
        vector: list[float],
        top_k: int,
        metadata_filter: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        qdrant_filter = None
        if metadata_filter:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))
                    for key, value in metadata_filter.items()
                ]
            )
        hits = self.client.search(
            collection_name=self.settings.qdrant_collection,
            query_vector=vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            chunk = Chunk(
                id=str(hit.id),
                text=str(payload.get("text", "")),
                source=str(payload.get("source", "")),
                metadata=dict(payload.get("metadata", {})),
            )
            results.append(RetrievedChunk(chunk=chunk, score=float(hit.score)))
        return results
