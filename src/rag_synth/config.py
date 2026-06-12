from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag_chunks"
    qdrant_timeout: float = 120.0
    qdrant_upsert_retries: int = 3

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    deepseek_timeout: float = 60.0
    deepseek_retries: int = 4

    modal_app_name: str = "rag-synthetic-generator"
    modal_embedding_function: str = "embed_texts"
    modal_rerank_function: str = "rerank_pairs"

    embedding_model: str = "Qwen/Qwen3-Embedding-4B"
    reranker_model: str = "Qwen/Qwen3-Reranker-4B"
    hf_token: str = ""
    embedding_dim: int = 1024

    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_top_k: int = 50
    final_context_top_k: int = Field(default=5, ge=1, le=10)

    batch_size: int = 16


@lru_cache
def get_settings() -> Settings:
    return Settings()
