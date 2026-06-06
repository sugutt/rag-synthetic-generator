import csv
from collections.abc import Iterable
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from rag_synth.schemas import Chunk

REQUIRED_COLUMNS = {"actual_sentence", "domain", "translatedText"}
SPLITS = ("train", "dev", "test")


def find_split_dirs(root: Path) -> dict[str, Path]:
    split_dirs: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_dir() and path.name in SPLITS and path.name not in split_dirs:
            split_dirs[path.name] = path
    return split_dirs


def iter_csv_files(root: Path) -> Iterable[tuple[str, Path]]:
    split_dirs = find_split_dirs(root)
    for split in SPLITS:
        split_dir = split_dirs.get(split)
        if not split_dir:
            continue
        for csv_path in split_dir.rglob("*.csv"):
            yield split, csv_path


def csv_to_chunks(csv_path: Path, split: str, dataset_root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    rel_path = str(csv_path.relative_to(dataset_root))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            actual_sentence = _clean_cell(row["actual_sentence"])
            translated_text = _clean_cell(row["translatedText"])
            domain = _clean_cell(row["domain"]) or "unknown"
            if not actual_sentence and not translated_text:
                continue

            text = (
                f"Domain: {domain}\n"
                f"Split: {split}\n"
                f"Kalenjin sentence: {actual_sentence}\n"
                f"English translation: {translated_text}"
            )
            chunk_id = str(uuid5(NAMESPACE_URL, f"{rel_path}:{row_index}:{actual_sentence}:{translated_text}"))
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=text,
                    source=rel_path,
                    metadata={
                        "dataset": "Anv-ke/Kalenjin",
                        "split": split,
                        "domain": domain,
                        "row_index": row_index,
                        "actual_sentence": actual_sentence,
                        "translatedText": translated_text,
                    },
                )
            )
    return chunks


def load_kalenjin_chunks(dataset_root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    csv_files = list(iter_csv_files(dataset_root))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found under train/dev/test folders below {dataset_root}"
        )
    for split, csv_path in csv_files:
        chunks.extend(csv_to_chunks(csv_path, split, dataset_root))
    return chunks


def _clean_cell(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
