import re
import uuid
from pathlib import Path

from rag_synth.schemas import Chunk


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_text(
    text: str,
    source: str,
    chunk_size: int,
    overlap: int,
    metadata: dict | None = None,
) -> list[Chunk]:
    text = normalize_text(text)
    if not text:
        return []

    words = text.split()
    chunks: list[Chunk] = []
    step = max(1, chunk_size - overlap)

    for index, start in enumerate(range(0, len(words), step)):
        part = " ".join(words[start : start + chunk_size]).strip()
        if not part:
            continue
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{index}:{part[:120]}"))
        chunks.append(
            Chunk(
                id=chunk_id,
                text=part,
                source=source,
                metadata={**(metadata or {}), "chunk_index": index, "word_start": start},
            )
        )
        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_file(path: Path, root: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    rel = str(path.relative_to(root))
    return chunk_text(text, rel, chunk_size, overlap, {"path": rel})
