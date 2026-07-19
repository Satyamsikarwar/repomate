"""
The Q&A agent.

This is the "agentic RAG" piece: instead of a single retrieve-then-answer
chain, the graph checks whether what it retrieved is actually good enough
to answer the question, and if not, rewrites the search query and tries
again (bounded by MAX_ATTEMPTS so it can't loop forever / rack up API cost).

Graph shape:

    retrieve -> grade --(insufficient, attempts left)--> retrieve
                     \--(sufficient, or out of attempts)--> answer -> END
"""

import logging
from typing import TypedDict, Literal

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from config import settings
from retrieval import search_chunks

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # initial retrieval + at most 1 refined retry


class AgentState(TypedDict):
    repo_name: str
    question: str
    search_query: str
    chunks: list[dict]
    attempts: int
    sufficient: bool
    answer: str


class GradeResult(BaseModel):
    sufficient: bool = Field(description="Whether the retrieved code chunks are enough to answer the question")
    refined_query: str = Field(description="If not sufficient, a better/narrower search query to try next. Empty string if sufficient.")


def _llm(temperature: float = 0.0, max_tokens: int | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=temperature,
        api_key=settings.openai_api_key,
        max_tokens=max_tokens,
    )


def _format_chunks(chunks: list[dict], max_chars_per_chunk: int = 2000) -> str:
    """
    Render chunks for the LLM (full content — used for the final answer,
    which genuinely needs the implementation detail). Each chunk is capped
    at max_chars_per_chunk as a safety net against an unusually large
    function/class blowing up the prompt.
    """
    parts = []
    for c in chunks:
        header = f"### {c['file_path']} :: {c['symbol_name']} ({c['symbol_type']}, lines {c['start_line']}-{c['end_line']})"
        if c.get("expansion_reason"):
            header += f"  [included via call graph: {c['expansion_reason']}]"
        content = c["content"]
        if len(content) > max_chars_per_chunk:
            content = content[:max_chars_per_chunk] + "\n... (truncated)"
        parts.append(f"{header}\n{content}")
    return "\n\n".join(parts) or "(no chunks retrieved)"


def _format_chunks_brief(chunks: list[dict], max_lines: int = 4) -> str:
    """
    Lightweight rendering used for grading only. Grading just needs to judge
    whether we're in the right area of the codebase — a signature plus the
    first few lines (usually the docstring/setup) is enough for that, and
    is far cheaper than sending full function bodies. The final answer step
    still gets full content via _format_chunks.
    """
    parts = []
    for c in chunks:
        header = f"### {c['file_path']} :: {c['symbol_name']} ({c['symbol_type']})"
        preview_lines = c["content"].splitlines()[:max_lines]
        preview = "\n".join(preview_lines)
        if len(c["content"].splitlines()) > max_lines:
            preview += "\n..."
        parts.append(f"{header}\n{preview}")
    return "\n\n".join(parts) or "(no chunks retrieved)"


def retrieve_node(state: AgentState) -> AgentState:
    query = state.get("search_query") or state["question"]
    attempt = state.get("attempts", 0) + 1
    logger.info(f"[retrieve] attempt={attempt} query={query!r}")

    chunks = search_chunks(
        state["repo_name"],
        query,
        top_k=5,
        expand_callees=True,   # pull in nested/helper functions via the call graph, not just similarity
        max_expansion=5,
        max_depth=3,           # covers chains like a -> b -> c -> d
    )

    return {
        **state,
        "chunks": chunks,
        "attempts": attempt,
    }


_GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You judge whether retrieved code snippets are sufficient to answer a "
     "question about a codebase. Be strict: if the snippets don't actually "
     "contain the answer, say so and suggest a better search query — for "
     "example a more specific function/class name, or different terminology "
     "a developer might have used in the code."),
    ("human",
     "Question: {question}\n\n"
     "Retrieved chunks:\n{chunks_text}\n\n"
     "Are these sufficient to answer the question well?"),
])


def grade_node(state: AgentState) -> AgentState:
    # Heuristic fast path: if the best similarity-search match is already a
    # very close hit, skip the LLM grading call entirely. This is the single
    # biggest latency win available without changing models — grading is a
    # full extra OpenAI round trip (~1.5s), and most of the time the first
    # retrieval pass is already good enough.
    #
    # `distance` is only present on the original similarity-search chunks
    # (not on call-graph-expanded ones), which is exactly what we want to
    # judge against here.
    distances = [c["distance"] for c in state["chunks"] if "distance" in c]
    best_distance = min(distances) if distances else 1.0

    if best_distance <= settings.grade_skip_distance_threshold:
        logger.info(
            f"[grade] heuristic skip — top match distance={best_distance:.3f} "
            f"<= threshold={settings.grade_skip_distance_threshold} (no LLM call made)"
        )
        return {**state, "sufficient": True, "search_query": state["question"]}

    # Grading only needs to judge whether we're in the right area of the
    # codebase — use the original similarity-search chunks (not the
    # call-graph-expanded ones, which exist to help the *answer* step) and
    # a brief signature+preview view instead of full function bodies.
    base_chunks = [c for c in state["chunks"] if "expansion_reason" not in c]
    chunks_text = _format_chunks_brief(base_chunks)

    grader = _llm(max_tokens=settings.grade_max_tokens).with_structured_output(GradeResult)
    result: GradeResult = grader.invoke(
        _GRADE_PROMPT.format_messages(question=state["question"], chunks_text=chunks_text)
    )

    logger.info(f"[grade] LLM call — sufficient={result.sufficient} (top_distance={best_distance:.3f})")

    return {
        **state,
        "sufficient": result.sufficient,
        "search_query": result.refined_query or state["question"],
    }


def _route_after_grade(state: AgentState) -> Literal["retrieve", "answer"]:
    if state["sufficient"] or state["attempts"] >= MAX_ATTEMPTS:
        return "answer"
    return "retrieve"


_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant answering questions about a codebase. "
     "Answer using only the provided code snippets. Reference specific "
     "file paths and function/class names in your answer. If the snippets "
     "genuinely don't contain the answer, say so plainly instead of guessing. "
     "Be concise — a focused paragraph or a short list is usually enough; "
     "don't pad the answer with restated context or filler."),
    ("human",
     "Question: {question}\n\n"
     "Relevant code:\n{chunks_text}\n\n"
     "Answer the question."),
])


def answer_node(state: AgentState) -> AgentState:
    chunks_text = _format_chunks(state["chunks"])

    llm = _llm(temperature=0.2, max_tokens=settings.answer_max_tokens)
    response = llm.invoke(
        _ANSWER_PROMPT.format_messages(question=state["question"], chunks_text=chunks_text)
    )

    logger.info("[answer] generated final answer")

    return {**state, "answer": response.content}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate_answer", answer_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", _route_after_grade, {"retrieve": "retrieve", "answer": "generate_answer"})
    graph.add_edge("generate_answer", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def ask(repo_name: str, question: str) -> dict:
    """Entry point used by the /ask endpoint."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set — add it to your .env file")

    graph = get_graph()
    initial_state: AgentState = {
        "repo_name": repo_name,
        "question": question,
        "search_query": question,
        "chunks": [],
        "attempts": 0,
        "sufficient": False,
        "answer": "",
    }

    final_state = graph.invoke(initial_state)

    return {
        "question": question,
        "answer": final_state["answer"],
        "attempts": final_state["attempts"],
        "sources": [
            {
                "file_path": c["file_path"],
                "symbol_name": c["symbol_name"],
                "lines": f"{c['start_line']}-{c['end_line']}",
                **({"included_via": c["expansion_reason"]} if c.get("expansion_reason") else {}),
            }
            for c in final_state["chunks"]
        ],
    }
