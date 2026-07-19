import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from logging_config import setup_logging
from db import init_db, SessionLocal, Repo, CodeChunk
from ingestion.pipeline import ingest_repo
from ingestion.embedder import embed_text
from agent.graph import ask as agent_ask
from retrieval import search_chunks, RepoNotReady

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="RepoMate", version="0.1.0")

print("Hello world")
@app.on_event("startup")
def on_startup():
    init_db()
    logger.info("RepoMate started up. DB initialized.")


class IngestRequest(BaseModel):
    source_url: str          # e.g. https://github.com/you/your-repo
    repo_name: str           # short name you'll refer to it by, e.g. "my-repo"
    branch_name: str


@app.post("/repos/ingest")
def ingest(req: IngestRequest):
    """
    Clone + chunk + embed a repo. Runs synchronously — fine for a first pass
    on a small/medium repo. We'll move this to a background job (Celery/RQ)
    once we get to the webhook-triggered PR review feature.
    """
    logger.info(f"Ingest requested: repo_name={req.repo_name} source_url={req.source_url}")
    try:
        result = ingest_repo(req.source_url, req.repo_name, req.branch_name)
        logger.info(f"Ingest finished: {result}")
        return result
    except Exception as e:
        logger.exception(f"Ingest failed for repo_name={req.repo_name}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/repos")
def list_repos():
    session = SessionLocal()
    try:
        repos = session.query(Repo).all()
        return [
            {"name": r.name, "source_url": r.source_url, "status": r.status}
            for r in repos
        ]
    finally:
        session.close()


class SearchRequest(BaseModel):
    repo_name: str
    query: str
    top_k: int = 5


@app.post("/search")
def search(req: SearchRequest):
    """
    Semantic search over a repo's code chunks using pgvector cosine distance.
    This is the raw retrieval — for a reasoned answer with citations, use /ask.
    """
    logger.info(f"Search requested: repo_name={req.repo_name} query={req.query!r} top_k={req.top_k}")
    try:
        return search_chunks(req.repo_name, req.query, req.top_k)
    except RepoNotReady as e:
        raise HTTPException(status_code=404, detail=str(e))

class AskRequest(BaseModel):
    repo_name: str
    question: str


@app.post("/ask")
def ask(req: AskRequest):
    """
    The agentic Q&A endpoint. Runs the LangGraph agent: retrieve -> grade
    -> (loop with a refined query if needed) -> answer with citations.
    """
    logger.info(f"Ask requested: repo_name={req.repo_name} question={req.question!r}")
    try:
        result = agent_ask(req.repo_name, req.question)
        logger.info(f"Ask finished: attempts={result['attempts']} sources={len(result['sources'])}")
        return result
    except RepoNotReady as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Ask failed for repo_name={req.repo_name}")
        raise HTTPException(status_code=500, detail=str(e))

