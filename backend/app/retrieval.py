import logging

from db import SessionLocal, Repo, CodeChunk
from ingestion.embedder import embed_text

logger = logging.getLogger(__name__)


class RepoNotReady(Exception):
    pass


def search_chunks(repo_name: str, query: str, top_k: int = 5) -> list[dict]:
    """
    Semantic search over a repo's code chunks. Shared by the /search endpoint
    and the LangGraph agent's retrieve node, so both stay in sync.
    """
    session = SessionLocal()
    try:
        repo = session.query(Repo).filter_by(name=repo_name).one_or_none()
        if repo is None:
            raise RepoNotReady(f"Repo '{repo_name}' not found")
        if repo.status != "ready":
            raise RepoNotReady(f"Repo status is '{repo.status}', not ready yet")

        query_vector = embed_text(query)

        results = (
            session.query(CodeChunk)
            .filter_by(repo_id=repo.id)
            .order_by(CodeChunk.embedding.cosine_distance(query_vector))
            .limit(top_k)
            .all()
        )

        logger.debug(f"search_chunks(repo={repo_name!r}, query={query!r}) -> {len(results)} results")

        return [
            {
                "file_path": c.file_path,
                "symbol_name": c.symbol_name,
                "symbol_type": c.symbol_type,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "content": c.content,
            }
            for c in results
        ]
    finally:
        session.close()
