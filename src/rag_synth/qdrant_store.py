import time

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from rag_synth.config import Settings
from rag_synth.schemas import Chunk, RetrievedChunk


class QdrantStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=settings.qdrant_timeout,
        )

    def ensure_collection(self) -> None:
        existing = [collection.name for collection in self.client.get_collections().collections]
        if self.settings.qdrant_collection in existing:
            return
        self.client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config=VectorParams(size=self.settings.embedding_dim, distance=Distance.COSINE),
        )

    def ensure_payload_indexes(self) -> None:
        for field in [
            "metadata.type",
            "metadata.domain",
            "metadata.headword",
            "metadata.source_file",
            "metadata.translation_language",
        ]:
            self.client.create_payload_index(
                collection_name=self.settings.qdrant_collection,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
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
        self.upsert_points(points)

    def upsert_points(self, points: list[PointStruct]) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.settings.qdrant_upsert_retries + 1):
            try:
                self.client.upsert(
                    collection_name=self.settings.qdrant_collection,
                    points=points,
                    wait=True,
                )
                return
            except Exception as error:
                last_error = error
                if attempt >= self.settings.qdrant_upsert_retries:
                    break
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(
            f"Qdrant upsert failed after {self.settings.qdrant_upsert_retries} attempts"
        ) from last_error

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
        hits = self._search_with_retry(vector, top_k, qdrant_filter)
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

    def scroll_by_metadata(self, metadata_filter: dict[str, str], limit: int = 10) -> list[RetrievedChunk]:
        qdrant_filter = Filter(
            must=[
                FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))
                for key, value in metadata_filter.items()
            ]
        )
        points = self._scroll_with_retry(qdrant_filter, limit)
        results: list[RetrievedChunk] = []
        for point in points:
            payload = point.payload or {}
            chunk = Chunk(
                id=str(point.id),
                text=str(payload.get("text", "")),
                source=str(payload.get("source", "")),
                metadata=dict(payload.get("metadata", {})),
            )
            results.append(RetrievedChunk(chunk=chunk, score=1.0))
        return results

    def _search_with_retry(
        self,
        vector: list[float],
        top_k: int,
        qdrant_filter: Filter | None,
    ):
        last_error: Exception | None = None
        for attempt in range(1, self.settings.qdrant_upsert_retries + 1):
            try:
                if hasattr(self.client, "search"):
                    return self.client.search(
                        collection_name=self.settings.qdrant_collection,
                        query_vector=vector,
                        limit=top_k,
                        query_filter=qdrant_filter,
                        with_payload=True,
                    )
                response = self.client.query_points(
                    collection_name=self.settings.qdrant_collection,
                    query=vector,
                    limit=top_k,
                    query_filter=qdrant_filter,
                    with_payload=True,
                )
                return response.points
            except Exception as error:
                last_error = error
                if attempt >= self.settings.qdrant_upsert_retries:
                    break
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(
            f"Qdrant search failed after {self.settings.qdrant_upsert_retries} attempts"
        ) from last_error

    def _scroll_with_retry(self, qdrant_filter: Filter, limit: int):
        last_error: Exception | None = None
        for attempt in range(1, self.settings.qdrant_upsert_retries + 1):
            try:
                points, _ = self.client.scroll(
                    collection_name=self.settings.qdrant_collection,
                    scroll_filter=qdrant_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
                return points
            except Exception as error:
                last_error = error
                if attempt >= self.settings.qdrant_upsert_retries:
                    break
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(
            f"Qdrant scroll failed after {self.settings.qdrant_upsert_retries} attempts"
        ) from last_error
