import os
from dotenv import load_dotenv
load_dotenv()
from langsmith import traceable
import logging

from app.db import SessionLocal, Repo, CodeChunk
from app.ingestion.embedder import embed_text

logger = logging.getLogger(__name__)

DEFAULT_MAX_EXPANSION = 5  # cap on how many extra chunks call-graph expansion can add


class RepoNotReady(Exception):
    pass


def _chunk_to_dict(c: CodeChunk, expansion_reason: str | None = None, distance: float | None = None) -> dict:
    d = {
        "file_path": c.file_path,
        "symbol_name": c.symbol_name,
        "symbol_type": c.symbol_type,
        "start_line": c.start_line,
        "end_line": c.end_line,
        "content": c.content,
    }
    if expansion_reason:
        d["expansion_reason"] = expansion_reason
    if distance is not None:
        d["distance"] = distance  # cosine distance from query, lower = better match
    return d


@traceable
def _expand_with_callees(
    session,
    repo_id: int,
    base_chunks: list[CodeChunk],
    max_expansion: int,
    max_depth: int = 2,
) -> list[dict]:
    """
    Call-graph expansion via breadth-first traversal — not just one hop.

    Given a -> b -> c -> d (a calls b, b calls c, c calls d), a single-hop
    version would only find b. This walks the graph outward: from a's
    called names, find b; from b's called names, find c; from c's called
    names, find d — up to max_depth hops, capped at max_expansion total
    chunks so a long call chain can't blow up the context window.

    Each round is one DB query (batched IN-lookup), so cost scales with
    depth, not with the size of the repo.

    Best-effort name resolution: matches purely by symbol_name within the
    repo. This can occasionally pull in the wrong function if two files
    define a same-named function/method — an acceptable tradeoff for a
    first version. A more precise version would resolve calls through
    imports/scope.
    """
    seen_ids = {c.id for c in base_chunks}
    expanded: list[dict] = []

    # The "frontier" is the set of chunks whose called_names we still need
    # to look up. We start from the base (similarity-search) chunks and
    # walk outward one call-hop at a time.
    frontier: list[CodeChunk] = base_chunks

    for depth in range(1, max_depth + 1):
        if len(expanded) >= max_expansion:
            break

        names_to_resolve: set[str] = set()
        for c in frontier:
            if c.called_names:
                names_to_resolve.update(c.called_names)

        if not names_to_resolve:
            break  # nothing further to expand — end of this branch of the call chain

        remaining_budget = max_expansion - len(expanded)
        candidates = (
            session.query(CodeChunk)
            .filter(
                CodeChunk.repo_id == repo_id,
                CodeChunk.symbol_name.in_(names_to_resolve),
                CodeChunk.symbol_type == "function",
            )
            .limit(remaining_budget * 3)  # overfetch a bit, dedup/truncate below
            .all()
        )

        next_frontier: list[CodeChunk] = []
        for c in candidates:
            if c.id in seen_ids:
                continue
            seen_ids.add(c.id)
            expanded.append(
                _chunk_to_dict(c, expansion_reason=f"{depth}-hop callee via call graph ({c.symbol_name})")
            )
            next_frontier.append(c)
            if len(expanded) >= max_expansion:
                break

        logger.info(f"[call-graph expansion] depth={depth} added {len(next_frontier)} chunk(s)")

        frontier = next_frontier  # next round expands *these* chunks' callees (c -> d, etc.)

    return expanded


@traceable
def search_chunks(
    repo_name: str,
    query: str,
    top_k: int = 5,
    expand_callees: bool = True,
    max_expansion: int = DEFAULT_MAX_EXPANSION,
    max_depth: int = 2,
) -> list[dict]:
    """
    Semantic search over a repo's code chunks, optionally followed by
    call-graph expansion (pulling in nested/helper functions — and their
    own nested calls, up to max_depth hops — that the top similarity-search
    results call, even if those helpers wouldn't have ranked highly on their
    own).

    Shared by the /search endpoint and the LangGraph agent's retrieve node.
    """
    session = SessionLocal()
    try:
        repo = session.query(Repo).filter_by(name=repo_name).one_or_none()
        if repo is None:
            raise RepoNotReady(f"Repo '{repo_name}' not found")
        if repo.status != "ready":
            raise RepoNotReady(f"Repo status is '{repo.status}', not ready yet")

        query_vector = embed_text(query)

        distance_col = CodeChunk.embedding.cosine_distance(query_vector).label("distance")
        results = (
            session.query(CodeChunk, distance_col)
            .filter(CodeChunk.repo_id == repo.id)
            .order_by(distance_col)
            .limit(top_k)
            .all()
        )
        print("result",results)

        logger.debug(f"search_chunks(repo={repo_name!r}, query={query!r}) -> {len(results)} similarity results")

        output = [_chunk_to_dict(c, distance=float(dist)) for c, dist in results]

        base_chunk_objs = [c for c, _dist in results]
        if expand_callees and base_chunk_objs:
            output.extend(_expand_with_callees(session, repo.id, base_chunk_objs, max_expansion, max_depth))

        return output
    finally:
        session.close()
