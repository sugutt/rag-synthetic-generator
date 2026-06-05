from pathlib import Path
import json

import pandas as pd

from rag_synth.io import ensure_parent
from rag_synth.schemas import DatasetRow


def export_rows(rows: list[DatasetRow], out: Path, fmt: str) -> None:
    ensure_parent(out)
    records = [row.model_dump(mode="json") for row in rows]
    if fmt == "jsonl":
        with out.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    elif fmt == "csv":
        pd.DataFrame(records).to_csv(out, index=False)
    elif fmt == "parquet":
        pd.DataFrame(records).to_parquet(out, index=False)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
