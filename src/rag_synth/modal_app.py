import modal

APP_NAME = "rag-synthetic-generator"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"
EMBEDDING_DIM = 1024

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "accelerate>=0.33.0",
        "sentence-transformers>=3.0.0",
        "torch>=2.3.0",
        "transformers>=4.43.0",
    )
)

app = modal.App(APP_NAME, image=image)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])


@app.cls(gpu="A10G", container_idle_timeout=300, secrets=[hf_secret])
class EmbeddingWorker:
    @modal.enter()
    def load(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)

    @modal.method()
    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=False,
            truncate_dim=EMBEDDING_DIM,
        )
        return embeddings.tolist()


@app.cls(gpu="A10G", container_idle_timeout=300, secrets=[hf_secret])
class RerankWorker:
    @modal.enter()
    def load(self):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(RERANKER_MODEL, trust_remote_code=True)

    @modal.method()
    def rerank(self, query: str, passages: list[str]) -> list[float]:
        pairs = [[query, passage] for passage in passages]
        scores = self.model.predict(pairs)
        return [float(score) for score in scores]


@app.function()
def embed_texts(texts: list[str]) -> list[list[float]]:
    return EmbeddingWorker().embed.remote(texts)


@app.function()
def rerank_pairs(query: str, passages: list[str]) -> list[float]:
    return RerankWorker().rerank.remote(query, passages)
