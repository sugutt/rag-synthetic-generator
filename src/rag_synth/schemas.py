from typing import Any, Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    text: str
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeedQuery(BaseModel):
    id: str
    query: str
    source_chunk_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeedTask(BaseModel):
    id: str
    task_type: str
    instruction: str
    input: str = ""
    reference_output: str = ""
    retrieval_query: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContextAttachment(BaseModel):
    chunk: Chunk
    retrieval_score: float | None = None
    rerank_score: float | None = None


class SeedTaskWithContexts(BaseModel):
    seed: SeedTask
    contexts: list[ContextAttachment]
    metadata: dict[str, Any] = Field(default_factory=dict)


class AugmentedTrainingRow(BaseModel):
    id: str
    augmentation_type: str
    instruction: str
    input: str = ""
    output: str
    reasoning: str = ""
    contexts: list[Chunk]
    source_seed_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    quality_status: Literal["accepted", "rejected"] = "accepted"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class RerankedChunk(BaseModel):
    chunk: Chunk
    retrieval_score: float
    rerank_score: float


class DatasetRow(BaseModel):
    id: str
    prompt: str
    answer: str
    contexts: list[Chunk]
    source_query_id: str
    score: float | None = None
    status: Literal["accepted", "rejected"] = "accepted"
    metadata: dict[str, Any] = Field(default_factory=dict)
