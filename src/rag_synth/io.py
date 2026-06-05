import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_text_files(root: Path) -> Iterable[tuple[Path, str]]:
    patterns = ("*.txt", "*.md", "*.rst")
    for pattern in patterns:
        for path in root.rglob(pattern):
            yield path, path.read_text(encoding="utf-8", errors="ignore")


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict]) -> int:
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path, model: type[T] | None = None) -> Iterable[T | dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            yield model.model_validate(payload) if model else payload
