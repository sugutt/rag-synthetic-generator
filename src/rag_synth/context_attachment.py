from collections.abc import Iterable

from rag_synth.retrieval import Retriever
from rag_synth.schemas import ContextAttachment, SeedTask, SeedTaskWithContexts


def attach_contexts_to_tasks(
    tasks: Iterable[SeedTask],
    retriever: Retriever,
    retrieval_top_k: int,
    context_top_k: int,
    rerank: bool = True,
) -> Iterable[SeedTaskWithContexts]:
    for task in tasks:
        candidates = retriever.hybrid_retrieve(
            task.retrieval_query,
            top_k=retrieval_top_k,
            metadata_filter=_metadata_filter_for_task(task),
        )
        if rerank and candidates:
            ranked = retriever.rerank(task.retrieval_query, candidates)
            contexts = [
                ContextAttachment(
                    chunk=item.chunk,
                    retrieval_score=item.retrieval_score,
                    rerank_score=item.rerank_score,
                )
                for item in ranked[:context_top_k]
            ]
        else:
            contexts = [
                ContextAttachment(chunk=item.chunk, retrieval_score=item.score)
                for item in candidates[:context_top_k]
            ]

        yield SeedTaskWithContexts(
            seed=task,
            contexts=contexts,
            metadata={
                "retrieval_top_k": retrieval_top_k,
                "context_top_k": context_top_k,
                "rerank": rerank,
            },
        )


def _metadata_filter_for_task(task: SeedTask) -> dict[str, str] | None:
    if task.task_type in {"translate_kalenjin_to_english", "translate_english_to_kalenjin"}:
        domain = task.metadata.get("domain")
        if domain:
            return {"type": "translation_pair", "domain": str(domain)}
        return {"type": "translation_pair"}
    if task.task_type in {"define_nandi_headword", "dictionary_example_translation"}:
        return {"type": "dictionary_entry"}
    if task.task_type == "explain_language_rule":
        return {"type": "language_rules"}
    return None
