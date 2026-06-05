import modal

from rag_synth.config import Settings


class ModalModelClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._embed_fn = None
        self._rerank_fn = None

    @property
    def embed_fn(self):
        if self._embed_fn is None:
            self._embed_fn = modal.Function.from_name(
                self.settings.modal_app_name,
                self.settings.modal_embedding_function,
            )
        return self._embed_fn

    @property
    def rerank_fn(self):
        if self._rerank_fn is None:
            self._rerank_fn = modal.Function.from_name(
                self.settings.modal_app_name,
                self.settings.modal_rerank_function,
            )
        return self._rerank_fn

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_fn.remote(texts)

    def rerank_pairs(self, query: str, passages: list[str]) -> list[float]:
        return self.rerank_fn.remote(query, passages)
