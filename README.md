# Medgemma2 Backend

FastAPI Medical RAG backend powered by **SQLAlchemy 2 + `psycopg[binary]` + `pgvector`** (`vector(1024)`) and an OpenAI-compatible **Ollama** host serving `medgemma2:e4b` and `bge-m3`.

## Features

- **Automatic Database Bootstrap**: Normalizes `postgresql://` -> `postgresql+psycopg://`, runs `CREATE EXTENSION IF NOT EXISTS vector;` on PostgreSQL, and creates `documents` and `document_chunks` tables automatically on startup.
- **Document Ingestion (`POST /api/documents`)**: Supports `.pdf` (via `pypdf`), `.txt`, and `.md`, chunking into ~800-character segments with 150-character overlap and 1024-dim `bge-m3` embeddings.
- **Cascade Management (`GET /api/documents`, `DELETE /api/documents/{doc_id}`)**: Lists documents with chunk counts and cascade-deletes chunks when removing a document.
- **Strict Grounded Medical RAG (`POST /api/chat`)**: Uses PostgreSQL `pgvector` cosine distance (`<=>`) retrieval and enforces a strict Thai/English context-only system prompt citing `[filename, chunk N]`.

## Environment Variables

Copy `.env.example` to `.env` for local development:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://host.docker.internal:11434/v1` | OpenAI-compatible Ollama endpoint |
| `LLM_API_KEY` | `ollama` | API key for Ollama OpenAI endpoint |
| `CHAT_MODEL` | `medgemma2:e4b` | Chat completion model |
| `EMBEDDING_MODEL` | `bge-m3` | 1024-dim embedding model |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/ragdb` | PostgreSQL connection URL |

## Local Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Start development server
uvicorn app.main:app --reload --port 8000
```

## API Endpoints

- `GET /health` — Service & database connectivity check
- `POST /api/documents` — Upload `.pdf`, `.txt`, or `.md` (`multipart/form-data`, field `file`)
- `GET /api/documents` — List uploaded documents with `chunk_count`
- `DELETE /api/documents/{doc_id}` — Delete a document and cascade-delete all chunks
- `POST /api/chat` — Query RAG pipeline with `{ "question": "...", "top_k": 4 }`, returning `{ "answer": "...", "citations": [...] }`

## CI/CD & GitOps

- Pushing to `develop` builds and pushes `ghcr.io/rag-medgemma2/medgemma2-backend:dev-<sha>` (and `dev-latest`), then updates `dev/backend.yaml` in `RAG-Medgemma2/Medgemma2-gitops`.
- Pushing to `main` builds and pushes `ghcr.io/rag-medgemma2/medgemma2-backend:prod-<sha>` (and `prod-latest`), then updates `prod/backend.yaml` in `RAG-Medgemma2/Medgemma2-gitops`.
- Requires repository secret `GITOPS_TOKEN` with `contents: write` on `RAG-Medgemma2/Medgemma2-gitops`.