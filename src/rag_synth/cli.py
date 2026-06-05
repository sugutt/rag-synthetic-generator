from pathlib import Path
from uuid import uuid4

import typer
from rich.console import Console

from rag_synth.chunking import chunk_file
from rag_synth.config import get_settings
from rag_synth.deepseek import DeepSeekGenerator
from rag_synth.exporters import export_rows
from rag_synth.io import read_jsonl, read_text_files, write_jsonl
from rag_synth.modal_client import ModalModelClient
from rag_synth.qdrant_store import QdrantStore
from rag_synth.retrieval import Retriever
from rag_synth.schemas import Chunk, DatasetRow, SeedQuery
from rag_synth.validation import validate_and_dedupe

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


@app.command()
def index(chunks_file: Path, batch_size: int | None = None) -> None:
    settings = get_settings()
    modal = ModalModelClient(settings)
    store = QdrantStore(settings)
    store.ensure_collection()
    chunks = list(read_jsonl(chunks_file, Chunk))
    size = batch_size or settings.batch_size
    for start in range(0, len(chunks), size):
        batch = chunks[start : start + size]
        vectors = modal.embed_texts([item.text for item in batch])
        store.upsert_chunks(batch, vectors)
        console.print(f"Indexed {min(start + size, len(chunks))}/{len(chunks)}")


@app.command()
def seed(
    chunks_file: Path,
    out: Path = Path("data/checkpoints/seeds.jsonl"),
    limit: int = 1000,
    queries_per_chunk: int = 3,
) -> None:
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
    rows = list(read_jsonl(rows_file, DatasetRow))
    export_rows(rows, out, format)
    console.print(f"Exported {len(rows)} rows to {out}")
