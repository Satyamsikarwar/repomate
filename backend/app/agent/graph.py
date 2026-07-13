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
    refined_query: str = Field(description="If not sufficient, a better/narrower search query to try next")
    reasoning: str = Field(description="One sentence on why")


def _llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=temperature,
        api_key=settings.openai_api_key,
    )


def retrieve_node(state: AgentState) -> AgentState:
    query = state.get("search_query") or state["question"]
    logger.info(f"[retrieve] attempt={state.get('attempts', 0) + 1} query={query!r}")

    chunks = search_chunks(state["repo_name"], query, top_k=5)

    return {
        **state,
        "chunks": chunks,
        "attempts": state.get("attempts", 0) + 1,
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
    chunks_text = "\n\n".join(
        f"### {c['file_path']} :: {c['symbol_name']} ({c['symbol_type']}, lines {c['start_line']}-{c['end_line']})\n{c['content']}"
        for c in state["chunks"]
    ) or "(no chunks retrieved)"

    grader = _llm().with_structured_output(GradeResult)
    result: GradeResult = grader.invoke(
        _GRADE_PROMPT.format_messages(question=state["question"], chunks_text=chunks_text)
    )

    logger.info(f"[grade] sufficient={result.sufficient} reasoning={result.reasoning!r}")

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
     "genuinely don't contain the answer, say so plainly instead of guessing."),
    ("human",
     "Question: {question}\n\n"
     "Relevant code:\n{chunks_text}\n\n"
     "Answer the question."),
])


def answer_node(state: AgentState) -> AgentState:
    chunks_text = "\n\n".join(
        f"### {c['file_path']} :: {c['symbol_name']} ({c['symbol_type']}, lines {c['start_line']}-{c['end_line']})\n{c['content']}"
        for c in state["chunks"]
    ) or "(no chunks retrieved)"

    llm = _llm(temperature=0.2)
    response = llm.invoke(
        _ANSWER_PROMPT.format_messages(question=state["question"], chunks_text=chunks_text)
    )

    logger.info("[answer] generated final answer")

    return {**state, "answer": response.content}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("answer", answer_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", _route_after_grade, {"retrieve": "retrieve", "answer": "answer"})
    graph.add_edge("answer", END)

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
            {"file_path": c["file_path"], "symbol_name": c["symbol_name"], "lines": f"{c['start_line']}-{c['end_line']}"}
            for c in final_state["chunks"]
        ],
    }
