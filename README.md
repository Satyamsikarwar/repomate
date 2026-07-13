# RepoMate — Step 1: Code-Aware Ingestion + Semantic Search

This is the foundation of the full project: clone a repo, chunk it at
function/class granularity (not naive fixed-size windows), embed each chunk,
and store it in Postgres with `pgvector` for semantic search.

## What's implemented so far
- `POST /repos/ingest` — clone a repo (public URL, or private via a GitHub PAT),
  walk its `.py`/`.js`/`.ts`/`.md` files, chunk each file by function/class
  using `tree-sitter`, embed every chunk locally (no API key needed), and
  store everything in Postgres.
- `POST /search` — semantic search over an ingested repo's chunks using
  pgvector cosine similarity.
- `GET /repos` — list ingested repos and their status.

## What's NOT implemented yet (coming in later steps)
- The actual LangGraph agent that reasons over retrieved chunks and answers
  questions / reviews PRs (Step 2)
- GitHub OAuth / webhook-triggered PR review (Step 3)
- Background job queue for ingestion (Celery/RQ) — right now ingestion runs
  synchronously in the request, which is fine for small/medium repos but
  will block on large ones
- Frontend

## Running it

```bash
cp .env.example .env
# If your test repo is private, set GITHUB_PAT in .env
# (ANTHROPIC_API_KEY isn't needed yet — only from Step 2 onward)

docker compose up --build
```

First startup will take a minute or two — it downloads the embedding model
(`all-MiniLM-L6-v2`, ~90MB) inside the container the first time it's used.

## Try it

1. Ingest your repo:
   ```bash
   curl -X POST http://localhost:8000/repos/ingest \
     -H "Content-Type: application/json" \
     -d '{"source_url": "https://github.com/<you>/<your-repo>", "repo_name": "my-repo"}'
   ```
   Response:
   ```json
   {"repo_name": "my-repo", "status": "ready", "total_chunks": 42}
   ```

2. Ask it something:
   ```bash
   curl -X POST http://localhost:8000/search \
     -H "Content-Type: application/json" \
     -d '{"repo_name": "my-repo", "query": "where is authentication handled?", "top_k": 3}'
   ```
   You'll get back the most semantically relevant functions/classes, with
   file path and line numbers — not just a fixed-size text blob.

3. Interactive API docs: http://localhost:8000/docs

## Why this architecture choice matters (for your resume talking points)
- **Code-aware chunking** (`tree_sitter`): naive RAG chunks every N
  characters, which frequently cuts a function in half. Chunking by
  AST node keeps each retrieved unit semantically whole — this alone
  is a meaningfully better retrieval strategy than most tutorial RAG
  projects, and it's a great thing to explain in an interview.
- **pgvector over a standalone vector DB**: keeps relational metadata
  (repo, file, status) and vectors in one transactional store — simpler
  ops story than running Postgres *and* Qdrant/Pinecone side by side,
  and a very realistic choice for a small-to-medium production system.
- **Local embeddings**: lets you iterate on ingestion without burning
  API calls or needing a key yet. We'll bring in an LLM (Claude, via
  `langchain-anthropic`) specifically for the reasoning/agent layer in
  Step 2, where it's actually needed.

## Next step
Once this is running and you've ingested your repo, we'll build the
LangGraph agent on top of `/search` — retrieve → decide if more context
is needed → answer, with LangSmith tracing turned on so you can show
the reasoning trace in your README/demo.
