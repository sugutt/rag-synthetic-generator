# RAG Synthetic Generator

Retriever and synthetic-data pipeline for Kalenjin/Nandi language tasks. The project turns raw bilingual data, dictionary entries, and language rules into a searchable knowledge base, then builds grounded training rows.

## What It Does

1. Prepare Kalenjin-English data and dictionary/language-rule sources.
2. Build unified knowledge chunks.
3. Embed chunks on Modal GPU with `Qwen/Qwen3-Embedding-4B`.
4. Store vectors and metadata in Qdrant Cloud.
5. Retrieve and rerank contexts with Qdrant + `Qwen/Qwen3-Reranker-4B`.
6. Create seed tasks for translation, dictionary QA, and language-rule QA.
7. Attach top contexts to each seed task.
8. Generate augmented training rows deterministically or with DeepSeek.
9. Reject low-quality rows and export accepted rows.

## Code Structure

Core package: `src/rag_synth`

- `cli.py`  
  Typer CLI entrypoint. Exposes commands such as `build-knowledge`, `index`, `retrieve`, `build-seed-tasks`, `attach-contexts`, and `generate-augmented`.

- `schemas.py`  
  Pydantic data contracts for chunks, seed tasks, context attachments, retrieved chunks, and final augmented training rows.

- `kalenjin_dataset.py`  
  Reads local Kalenjin CSV data from `train`, `dev`, and `test` folders and converts rows into chunks.

- `knowledge_base.py`  
  Builds unified knowledge chunks from:
  - English-only Kalenjin translation pairs
  - dictionary entries
  - `language_rules.md`

- `modal_app.py`  
  Modal GPU workers for embedding and reranking.

- `modal_client.py`  
  Local client wrapper that calls deployed Modal functions.

- `qdrant_store.py`  
  Qdrant Cloud collection setup, payload indexing, vector search, metadata scroll, and retry logic.

- `retrieval.py`  
  Hybrid retrieval layer. Combines semantic search with exact dictionary headword lookup and task-aware metadata filters.

- `seed_tasks.py`  
  Creates structured seed tasks from pairs, dictionary entries, and language-rule sections.

- `context_attachment.py`  
  Retrieves and optionally reranks contexts for each seed task.

- `augmentation.py`  
  Smart-switch augmentation engine. Routes each seed task to deterministic or DeepSeek-backed generators.

- `augmentation_templates.py`  
  Deterministic row builders and DeepSeek prompt builders.

- `deepseek.py`  
  DeepSeek/OpenAI-compatible API client for synthetic row generation.

- `validation.py`  
  Quality gates for pre-generation and post-generation rejection, dedupe, language checks, and grounding checks.

- `language_detection.py`  
  Lightweight English/Swahili relabeling helper for cleaning translation data.

- `exporters.py`  
  Exports accepted rows as JSONL, CSV, or Parquet.

Tests live in `tests/` and cover chunking, knowledge building, language detection, retrieval routing, context attachment, seed tasks, and augmentation.

## Data Layout

- `data/raw`  
  Original CSV/XLSX source files.

- `data/dictionary`  
  Dictionary-derived files such as `synthetic_text_fields.json`.

- `data/processed`  
  Cleaned and relabelled bilingual pairs, including English-only pairs.

- `data/checkpoints`  
  Intermediate pipeline files: unified chunks, seed tasks, context-attached seeds.

- `data/generated`  
  Accepted generated training rows.

- `data/rejected`  
  Rejected rows with rejection reasons.

- `language_rules.md`  
  Practical Nandi/Kalenjin grammar and orthography notes used as generation guidance.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Fill in `.env` with Qdrant, Modal, and optional DeepSeek settings.

Authenticate Modal:

```powershell
python -m modal setup
```

If Hugging Face model access needs a token:

```powershell
python -m modal secret create huggingface-secret HF_TOKEN=hf_your_token
```

Deploy Modal GPU workers:

```powershell
python -m modal deploy src/rag_synth/modal_app.py
```

## Main Pipeline

Build unified knowledge chunks:

```powershell
rag-synth build-knowledge --pairs-file data/processed/kalenjin_translation_pairs_english_only.json --dictionary-file data/dictionary/synthetic_text_fields.json --language-rules-file language_rules.md --out data/checkpoints/unified_knowledge_chunks.jsonl
```

Index chunks in Qdrant:

```powershell
rag-synth index data/checkpoints/unified_knowledge_chunks.jsonl --embed-batch-size 512 --upsert-batch-size 64
rag-synth ensure-qdrant-indexes
```

Run retrieval checks:

```powershell
rag-synth retrieve "What does aba mean in Nandi?" --top-k 3
rag-synth retrieve "Explain Kalenjin word order verb first" --top-k 3
rag-synth retrieve "sentence about breathing" --domain Healthcare --type translation_pair --top-k 3
```

Build seed tasks:

```powershell
rag-synth build-seed-tasks --pairs-file data/processed/kalenjin_translation_pairs_english_only.json --dictionary-file data/dictionary/synthetic_text_fields.json --language-rules-file language_rules.md --out data/checkpoints/seed_tasks.jsonl --pair-limit 5000 --dictionary-limit 2000
```

Attach retrieval contexts:

```powershell
rag-synth attach-contexts data/checkpoints/seed_tasks.jsonl --out data/checkpoints/seed_tasks_with_contexts.jsonl --limit 100
```

Generate deterministic augmented rows without DeepSeek:

```powershell
rag-synth generate-augmented data/checkpoints/seed_tasks_with_contexts.jsonl --out data/generated/pilot_rows.jsonl --rejected-out data/rejected/pilot_rows_rejected.jsonl --limit 100 --no-deepseek
```

Generate hybrid augmented rows with DeepSeek when `DEEPSEEK_API_KEY` is set:

```powershell
rag-synth generate-augmented data/checkpoints/seed_tasks_with_contexts.jsonl --out data/generated/pilot_rows.jsonl --rejected-out data/rejected/pilot_rows_rejected.jsonl --limit 200
```

Export accepted rows:

```powershell
rag-synth export data/generated/pilot_rows.jsonl --format parquet --out data/generated/final.parquet
```

## Important Data Contracts

### Knowledge Chunk

Stored in Qdrant as:

```json
{
  "id": "...",
  "text": "Type: translation_pair\nDomain: Healthcare\nKalenjin: ...\nEnglish: ...",
  "source": "train.csv:123",
  "metadata": {
    "type": "translation_pair",
    "domain": "Healthcare",
    "source_file": "train.csv"
  }
}
```

### Seed Task

```json
{
  "id": "...",
  "task_type": "translate_kalenjin_to_english",
  "instruction": "Translate the Kalenjin sentence into English.",
  "input": "...",
  "reference_output": "...",
  "retrieval_query": "...",
  "metadata": {}
}
```

### Final Augmented Row

```json
{
  "id": "...",
  "augmentation_type": "translation",
  "instruction": "...",
  "input": "...",
  "output": "...",
  "reasoning": "Brief grounding rationale.",
  "contexts": [],
  "source_seed_id": "...",
  "metadata": {},
  "quality_status": "accepted"
}
```

## Quality Gates

Rows can be rejected before or after generation.

Common rejection reasons:

- `missing_contexts`
- `context_encoding_artifact`
- `encoding_artifact`
- `non_english_translation_context`
- `missing_translation_pair_context`
- `missing_dictionary_context`
- `swahili_leakage`
- `wrong_translation_direction`
- `duplicate`
- `low_context_overlap`

Rejected rows are written to `data/rejected` with the rejection reason in metadata.

## Useful Commands

Count a JSONL file:

```powershell
@'
from pathlib import Path
path = Path("data/generated/pilot_rows.jsonl")
print(sum(1 for line in path.open(encoding="utf-8") if line.strip()))
'@ | python -
```

Run tests:

```powershell
python -m pytest -q
```

Check deployed Modal apps:

```powershell
python -m modal app list
```
