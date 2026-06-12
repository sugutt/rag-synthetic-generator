from pathlib import Path
import json
from time import perf_counter
from uuid import uuid4

import typer
from rich.console import Console

from rag_synth.chunking import chunk_file
from rag_synth.config import get_settings
from rag_synth.io import ensure_parent, read_jsonl, read_text_files, write_jsonl
from rag_synth.kalenjin_dataset import load_kalenjin_chunks
from rag_synth.schemas import AugmentedTrainingRow, Chunk, DatasetRow, SeedQuery, SeedTask

app = typer.Typer(help="Retriever and synthetic data generator.")
console = Console()


@app.command()
def chunk(source_dir: Path, out: Path = Path("data/checkpoints/chunks.jsonl")) -> None:
    settings = get_settings()
    chunks: list[Chunk] = []
    for path, _ in read_text_files(source_dir):
        chunks.extend(chunk_file(path, source_dir, settings.chunk_size, settings.chunk_overlap))
    count = write_jsonl(out, chunks)
    console.print(f"Wrote {count} chunks to {out}")


@app.command("chunk-kalenjin")
def chunk_kalenjin(
    dataset_root: Path = typer.Argument(
        ...,
        help="Root containing the Hugging Face cache/extracted train, dev, and test folders.",
    ),
    out: Path = Path("data/checkpoints/kalenjin_chunks.jsonl"),
) -> None:
    chunks = load_kalenjin_chunks(dataset_root)
    count = write_jsonl(out, chunks)
    console.print(f"Wrote {count} Kalenjin chunks to {out}")


@app.command("build-knowledge")
def build_knowledge(
    pairs_file: Path = Path("data/processed/kalenjin_translation_pairs_english_only.json"),
    dictionary_file: Path = Path("data/dictionary/synthetic_text_fields.json"),
    language_rules_file: Path = Path("language_rules.md"),
    out: Path = Path("data/checkpoints/unified_knowledge_chunks.jsonl"),
) -> None:
    from rag_synth.knowledge_base import build_knowledge_chunks

    chunks = build_knowledge_chunks(pairs_file, dictionary_file, language_rules_file)
    count = write_jsonl(out, chunks)
    console.print(f"Wrote {count} unified knowledge chunks to {out}")


@app.command("build-seed-tasks")
def build_seed_tasks(
    pairs_file: Path = Path("data/processed/kalenjin_translation_pairs_english_only.json"),
    dictionary_file: Path = Path("data/dictionary/synthetic_text_fields.json"),
    language_rules_file: Path = Path("language_rules.md"),
    out: Path = Path("data/checkpoints/seed_tasks.jsonl"),
    pair_limit: int = typer.Option(5_000, "--pair-limit", help="Number of pair records to sample."),
    dictionary_limit: int = typer.Option(
        2_000,
        "--dictionary-limit",
        help="Number of dictionary entries to sample.",
    ),
    reverse_translation: bool = typer.Option(
        True,
        "--reverse-translation/--no-reverse-translation",
        help="Include English-to-Kalenjin translation seeds.",
    ),
) -> None:
    from rag_synth.seed_tasks import build_seed_tasks as build_tasks

    tasks = build_tasks(
        pairs_file=pairs_file,
        dictionary_file=dictionary_file,
        language_rules_file=language_rules_file,
        pair_limit=pair_limit,
        dictionary_limit=dictionary_limit,
        include_reverse_translation=reverse_translation,
    )
    count = write_jsonl(out, tasks)
    console.print(f"Wrote {count} seed tasks to {out}")


@app.command()
def index(
    chunks_file: Path,
    batch_size: int | None = None,
    embed_batch_size: int | None = typer.Option(
        None,
        "--embed-batch-size",
        help="Number of chunks to embed per Modal call. Defaults to --batch-size.",
    ),
    upsert_batch_size: int | None = typer.Option(
        None,
        "--upsert-batch-size",
        help="Number of vectors to upload to Qdrant per request. Defaults to --batch-size.",
    ),
    start: int = typer.Option(0, "--start", help="Chunk offset to resume from."),
    limit: int | None = typer.Option(None, "--limit", help="Maximum chunks to index."),
) -> None:
    from rag_synth.modal_client import ModalModelClient
    from rag_synth.qdrant_store import QdrantStore

    settings = get_settings()
    modal = ModalModelClient(settings)
    store = QdrantStore(settings)
    store.ensure_collection()
    chunks = list(read_jsonl(chunks_file, Chunk))
    end = len(chunks) if limit is None else min(len(chunks), start + limit)
    size = batch_size or settings.batch_size
    embed_size = embed_batch_size or size
    upsert_size = upsert_batch_size or size
    for batch_start in range(start, end, embed_size):
        embed_batch = chunks[batch_start : min(batch_start + embed_size, end)]
        embed_started = perf_counter()
        vectors = modal.embed_texts([item.text for item in embed_batch])
        embed_seconds = perf_counter() - embed_started

        upsert_started = perf_counter()
        for upsert_start in range(0, len(embed_batch), upsert_size):
            upsert_chunks = embed_batch[upsert_start : upsert_start + upsert_size]
            upsert_vectors = vectors[upsert_start : upsert_start + upsert_size]
            store.upsert_chunks(upsert_chunks, upsert_vectors)
        upsert_seconds = perf_counter() - upsert_started

        indexed = min(batch_start + embed_size, end)
        console.print(
            f"Indexed {indexed}/{len(chunks)} "
            f"(embed={embed_seconds:.2f}s, qdrant={upsert_seconds:.2f}s)"
        )


@app.command("ensure-qdrant-indexes")
def ensure_qdrant_indexes() -> None:
    from rag_synth.qdrant_store import QdrantStore

    settings = get_settings()
    store = QdrantStore(settings)
    store.ensure_payload_indexes()
    console.print(f"Ensured payload indexes on {settings.qdrant_collection}")


@app.command()
def retrieve(
    query: str,
    top_k: int = typer.Option(5, "--top-k", help="Number of results to print."),
    type: str | None = typer.Option(None, "--type", help="Filter metadata.type."),
    domain: str | None = typer.Option(None, "--domain", help="Filter metadata.domain."),
    headword: str | None = typer.Option(None, "--headword", help="Exact dictionary headword."),
    rerank: bool = typer.Option(False, "--rerank", help="Rerank candidates with Modal reranker."),
) -> None:
    from rag_synth.retrieval import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    metadata_filter = {
        key: value
        for key, value in {
            "type": type,
            "domain": domain,
            "headword": headword.lower() if headword else None,
        }.items()
        if value
    }
    results = retriever.hybrid_retrieve(
        query,
        top_k=top_k,
        metadata_filter=metadata_filter or None,
        include_exact=not headword,
    )
    if headword:
        exact = retriever.store.scroll_by_metadata(
            {"type": "dictionary_entry", "headword": headword.lower()},
            limit=top_k,
        )
        results = exact + [result for result in results if result.chunk.id not in {e.chunk.id for e in exact}]
        results = results[:top_k]

    if rerank and results:
        ranked = retriever.rerank(query, results)
        for index, result in enumerate(ranked[:top_k], start=1):
            _print_retrieved(index, result.chunk, result.rerank_score, "rerank")
    else:
        for index, result in enumerate(results[:top_k], start=1):
            _print_retrieved(index, result.chunk, result.score, "score")


def _print_retrieved(index: int, chunk: Chunk, score: float, score_label: str) -> None:
    metadata = chunk.metadata
    preview = " ".join(chunk.text.split())[:600]
    console.print(
        f"\n{index}. {score_label}={score:.4f} "
        f"type={metadata.get('type')} domain={metadata.get('domain')} source={chunk.source}"
    )
    if metadata.get("headword"):
        console.print(f"   headword={metadata.get('headword')}")
    if metadata.get("section"):
        console.print(f"   section={metadata.get('section')}")
    console.print(f"   {preview}")


@app.command("attach-contexts")
def attach_contexts(
    seed_tasks_file: Path,
    out: Path = Path("data/checkpoints/seed_tasks_with_contexts.jsonl"),
    limit: int | None = typer.Option(None, "--limit", help="Maximum seed tasks to process."),
    start: int = typer.Option(0, "--start", help="Seed task offset to start from."),
    retrieval_top_k: int = typer.Option(50, "--retrieval-top-k", help="Candidates to retrieve."),
    context_top_k: int = typer.Option(5, "--context-top-k", help="Contexts to keep."),
    rerank: bool = typer.Option(True, "--rerank/--no-rerank", help="Use Modal reranker."),
    append: bool = typer.Option(False, "--append", help="Append to output instead of overwriting."),
) -> None:
    from itertools import islice

    from rag_synth.context_attachment import attach_contexts_to_tasks
    from rag_synth.retrieval import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    tasks = read_jsonl(seed_tasks_file, SeedTask)
    selected_tasks = islice(tasks, start, None if limit is None else start + limit)
    attached = attach_contexts_to_tasks(
        selected_tasks,
        retriever=retriever,
        retrieval_top_k=retrieval_top_k,
        context_top_k=context_top_k,
        rerank=rerank,
    )
    ensure_parent(out)
    count = 0
    mode = "a" if append else "w"
    with out.open(mode, encoding="utf-8") as handle:
        for item in attached:
            handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
            count += 1
            if count % 10 == 0:
                console.print(f"Attached contexts for {count} seed tasks")
    console.print(f"Wrote contexts for {count} seed tasks to {out}")


@app.command("generate-augmented")
def generate_augmented(
    seed_contexts_file: Path,
    out: Path = Path("data/generated/pilot_rows.jsonl"),
    rejected_out: Path = Path("data/rejected/pilot_rows_rejected.jsonl"),
    limit: int | None = typer.Option(None, "--limit", help="Maximum context-attached seeds."),
    start: int = typer.Option(0, "--start", help="Context-attached seed offset to start from."),
    append: bool = typer.Option(False, "--append", help="Append to outputs instead of overwriting."),
    augmentation_types: str | None = typer.Option(
        None,
        "--augmentation-types",
        help="Comma-separated augmentation types to allow.",
    ),
    no_deepseek: bool = typer.Option(False, "--no-deepseek", help="Skip DeepSeek-backed rows."),
    deepseek_only: bool = typer.Option(False, "--deepseek-only", help="Generate all rows with DeepSeek."),
) -> None:
    from itertools import islice

    from rag_synth.augmentation import AugmentationEngine
    from rag_synth.schemas import SeedTaskWithContexts
    from rag_synth.validation import augmented_row_fingerprint, validate_augmented_row

    settings = get_settings()
    allowed_types = _parse_csv_option(augmentation_types)
    allow_deepseek = not no_deepseek
    deepseek = None
    if allow_deepseek:
        if not settings.deepseek_api_key:
            if deepseek_only:
                raise typer.BadParameter("DEEPSEEK_API_KEY is required with --deepseek-only")
            allow_deepseek = False
            console.print("DEEPSEEK_API_KEY is not set; DeepSeek-backed rows will be skipped.")
        else:
            from rag_synth.deepseek import DeepSeekGenerator

            deepseek = DeepSeekGenerator(settings)

    engine = AugmentationEngine(
        deepseek=deepseek,
        allow_deepseek=allow_deepseek,
        deepseek_only=deepseek_only,
        augmentation_types=allowed_types,
    )
    ensure_parent(out)
    ensure_parent(rejected_out)
    mode = "a" if append else "w"
    seen: set[str] = set()
    if append and out.exists():
        for existing_row in read_jsonl(out, AugmentedTrainingRow):
            seen.add(augmented_row_fingerprint(existing_row))
    accepted_count = 0
    rejected_count = 0
    selected_items = islice(
        read_jsonl(seed_contexts_file, SeedTaskWithContexts),
        start,
        None if limit is None else start + limit,
    )
    with out.open(mode, encoding="utf-8") as accepted_handle, rejected_out.open(
        mode,
        encoding="utf-8",
    ) as rejected_handle:
        for item_index, item in enumerate(selected_items, start=1):
            for row in engine.generate(item):
                if row.quality_status == "rejected":
                    _write_augmented_row(rejected_handle, row)
                    rejected_count += 1
                    continue
                rejection_reason = validate_augmented_row(row, seen)
                if rejection_reason is not None:
                    row.quality_status = "rejected"
                    row.metadata["rejection_reason"] = rejection_reason
                    _write_augmented_row(rejected_handle, row)
                    rejected_count += 1
                else:
                    row.quality_status = "accepted"
                    _write_augmented_row(accepted_handle, row)
                    accepted_count += 1
            if item_index % 10 == 0:
                console.print(
                    f"Processed {item_index} seeds "
                    f"(accepted={accepted_count}, rejected={rejected_count})"
                )
    console.print(
        f"Wrote {accepted_count} accepted rows to {out}; "
        f"{rejected_count} rejected rows to {rejected_out}"
    )


def _parse_csv_option(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def _write_augmented_row(handle, row: AugmentedTrainingRow) -> None:
    handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


@app.command()
def seed(
    chunks_file: Path,
    out: Path = Path("data/checkpoints/seeds.jsonl"),
    limit: int = 1000,
    queries_per_chunk: int = 3,
) -> None:
    from rag_synth.deepseek import DeepSeekGenerator

    settings = get_settings()
    generator = DeepSeekGenerator(settings)
    seeds: list[SeedQuery] = []
    for chunk_item in read_jsonl(chunks_file, Chunk):
        if len(seeds) >= limit:
            break
        for query in generator.generate_seed_queries(chunk_item, queries_per_chunk):
            seeds.append(
                SeedQuery(
                    id=str(uuid4()),
                    query=query,
                    source_chunk_id=chunk_item.id,
                    metadata={"source": chunk_item.source},
                )
            )
            if len(seeds) >= limit:
                break
    count = write_jsonl(out, seeds)
    console.print(f"Wrote {count} seed queries to {out}")


@app.command()
def generate(
    seeds_file: Path,
    out: Path = Path("data/generated/rows.jsonl"),
    limit: int = 50_000,
) -> None:
    from rag_synth.deepseek import DeepSeekGenerator
    from rag_synth.retrieval import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    generator = DeepSeekGenerator(settings)
    rows: list[DatasetRow] = []
    for seed_item in read_jsonl(seeds_file, SeedQuery):
        if len(rows) >= limit:
            break
        reranked = retriever.retrieve_and_rerank(seed_item.query)
        contexts = [item.chunk for item in reranked[: settings.final_context_top_k]]
        if not contexts:
            continue
        rows.append(generator.generate_row(seed_item, contexts))
        if len(rows) % 100 == 0:
            write_jsonl(out, rows)
            console.print(f"Generated checkpoint: {len(rows)} rows")
    count = write_jsonl(out, rows)
    console.print(f"Wrote {count} generated rows to {out}")


@app.command()
def validate(
    rows_file: Path,
    out: Path = Path("data/generated/validated.jsonl"),
    rejected_out: Path = Path("data/rejected/rejected.jsonl"),
) -> None:
    from rag_synth.validation import validate_and_dedupe

    rows = list(read_jsonl(rows_file, DatasetRow))
    accepted, rejected = validate_and_dedupe(rows)
    write_jsonl(out, accepted)
    write_jsonl(rejected_out, rejected)
    console.print(f"Accepted {len(accepted)} rows; rejected {len(rejected)} rows")


@app.command()
def export(
    rows_file: Path,
    out: Path,
    format: str = typer.Option("jsonl", "--format", help="jsonl, csv, or parquet"),
) -> None:
    from rag_synth.exporters import export_rows

    rows = list(read_jsonl(rows_file, DatasetRow))
    export_rows(rows, out, format)
    console.print(f"Exported {len(rows)} rows to {out}")


@app.command("relabel-translations")
def relabel_translations(
    input_file: Path = Path("data/processed/kalenjin_english_pairs.json"),
    out: Path = Path("data/processed/kalenjin_translation_pairs_relabelled.json"),
) -> None:
    from rag_synth.language_detection import relabel_translation_file

    summary = relabel_translation_file(input_file, out)
    console.print(f"Wrote relabelled translations to {out}")
    for language, count in sorted(summary.items()):
        console.print(f"{language}: {count}")
