# RAG Synthetic Generator

A retriever and synthetic data generator pipeline:

1. Chunk raw documents.
2. Embed chunks on Modal GPU with `Qwen/Qwen3-Embedding-4B`.
3. Store vectors and metadata in Qdrant Cloud.
4. Generate seed queries.
5. Retrieve candidates from Qdrant with `top_k=50`.
6. Rerank on Modal GPU with `Qwen/Qwen3-Reranker-4B`.
7. Keep the best 3-5 contexts.
8. Generate dataset rows with DeepSeek.
9. Validate, dedupe, and score rows.
10. Export JSONL, CSV, or Parquet.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Fill in `.env`, then authenticate Modal:

```powershell
modal setup
```

If your Hugging Face model access needs a token, create a Modal secret:

```powershell
modal secret create huggingface-secret HF_TOKEN=hf_your_token
```

## Modal Workers

Deploy GPU workers:

```powershell
modal deploy src/rag_synth/modal_app.py
```

## Local Pipeline Commands

Chunk the Kalenjin dataset from your local extracted dataset path. The command searches
under the root for extracted `train`, `dev`, and `test` folders and reads CSV files containing
`actual_sentence`, `domain`, and `translatedText`.

```powershell
rag-synth chunk-kalenjin path/to/Kalenjin --out data/checkpoints/kalenjin_chunks.jsonl
```

Chunk documents:

```powershell
rag-synth chunk data/raw --out data/checkpoints/chunks.jsonl
```

Embed and index chunks:

```powershell
rag-synth index data/checkpoints/chunks.jsonl
```

Generate seed queries:

```powershell
rag-synth seed data/checkpoints/chunks.jsonl --out data/checkpoints/seeds.jsonl --limit 1000
```

Build dataset rows:

```powershell
rag-synth generate data/checkpoints/seeds.jsonl --out data/generated/rows.jsonl --limit 50000
```

Validate and export:

```powershell
rag-synth validate data/generated/rows.jsonl --out data/generated/validated.jsonl
rag-synth export data/generated/validated.jsonl --format parquet --out data/generated/final.parquet
```

## Storage Layout

- `data/raw`: source documents
- `data/checkpoints`: chunks, seeds, retrieval/rerank checkpoints
- `data/generated`: accepted generated rows
- `data/rejected`: rejected rows
- `logs`: run logs
