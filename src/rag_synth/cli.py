from pathlib import Path
from time import perf_counter
from uuid import uuid4

import typer
from rich.console import Console

from rag_synth.chunking import chunk_file
from rag_synth.config import get_settings
from rag_synth.io import read_jsonl, read_text_files, write_jsonl
from rag_synth.kalenjin_dataset import load_kalenjin_chunks
from rag_synth.schemas import Chunk, DatasetRow, SeedQuery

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
