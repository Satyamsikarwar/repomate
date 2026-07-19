"""
Code-aware chunking.

Naive RAG chunks text every N characters, which frequently slices a function
in half and destroys retrieval quality on code. Instead, we parse the file
with tree-sitter and emit one chunk per top-level function/class, keeping
each chunk semantically whole.

Falls back to fixed-size chunking for files tree-sitter can't parse
(e.g. non-code files, or languages we haven't wired up yet).
"""

from dataclasses import dataclass
from tree_sitter_languages import get_parser


@dataclass
class Chunk:
    symbol_name: str
    symbol_type: str  # "function" | "class" | "module_fallback"
    start_line: int
    end_line: int
    content: str
    called_names: list[str]  # names of functions/methods called within this chunk's body


# Tree-sitter node types that represent a "chunkable unit" per language.
_CHUNK_NODE_TYPES = {
    "python": {"function_definition", "class_definition"},
    "javascript": {"function_declaration", "class_declaration", "method_definition"},
    "typescript": {"function_declaration", "class_declaration", "method_definition"},
}

# Tree-sitter node type representing a function/method call expression, per language.
_CALL_NODE_TYPES = {
    "python": "call",
    "javascript": "call_expression",
    "typescript": "call_expression",
}

_EXT_TO_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
}


def _fallback_chunks(source: str, max_lines: int = 60) -> list[Chunk]:
    """Fixed-size fallback: split by line windows, used when we can't parse the file."""
    lines = source.splitlines()
    chunks = []
    for i in range(0, len(lines), max_lines):
        window = lines[i : i + max_lines]
        if not any(line.strip() for line in window):
            continue
        chunks.append(
            Chunk(
                symbol_name=f"lines_{i+1}_{i+len(window)}",
                symbol_type="module_fallback",
                start_line=i + 1,
                end_line=i + len(window),
                content="\n".join(window),
                called_names=[],
            )
        )
    return chunks


def _extract_name(node, source_bytes: bytes) -> str:
    """Pull the identifier (function/class name) out of a tree-sitter node."""
    for child in node.children:
        if child.type == "identifier":
            return source_bytes[child.start_byte : child.end_byte].decode("utf-8")
    return "anonymous"


def _rightmost_identifier(node, source_bytes: bytes) -> str | None:
    """
    For a call target like `self.repo.save(...)`, tree-sitter gives us an
    `attribute` node, not a plain identifier. We want the rightmost name
    (`save`) since that's what a function/method chunk would be named.
    """
    if node.type == "identifier":
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8")
    if node.type == "attribute":
        attr_node = node.child_by_field_name("attribute")
        if attr_node is not None:
            return source_bytes[attr_node.start_byte : attr_node.end_byte].decode("utf-8")
    # Fallback: last identifier-like child, found by walking
    last = None
    for child in node.children:
        found = _rightmost_identifier(child, source_bytes)
        if found:
            last = found
    return last


def _extract_called_names(node, source_bytes: bytes, call_node_type: str) -> list[str]:
    """
    Walk a chunk's subtree and collect the names of every function/method
    called within it. Used to build a lightweight call graph: at retrieval
    time we can look up these names as chunks and pull them in even if they
    wouldn't have ranked highly by similarity search alone.
    """
    names: list[str] = []

    def walk(n):
        if n.type == call_node_type:
            fn_node = n.child_by_field_name("function")
            if fn_node is not None:
                name = _rightmost_identifier(fn_node, source_bytes)
                if name and name not in names:
                    names.append(name)
        for child in n.children:
            walk(child)

    walk(node)
    return names


def chunk_file(file_path: str, source: str) -> list[Chunk]:
    ext = "." + file_path.rsplit(".", 1)[-1] if "." in file_path else ""
    language = _EXT_TO_LANGUAGE.get(ext)

    if language is None:
        return _fallback_chunks(source)

    try:
        parser = get_parser(language)
        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
    except Exception:
        # Parser not available or file has a syntax error — don't fail ingestion, just fall back
        return _fallback_chunks(source)

    target_types = _CHUNK_NODE_TYPES[language]
    call_node_type = _CALL_NODE_TYPES[language]
    chunks: list[Chunk] = []

    def walk(node):
        if node.type in target_types:
            name = _extract_name(node, source_bytes)
            content = source_bytes[node.start_byte : node.end_byte].decode("utf-8")
            symbol_type = "class" if "class" in node.type else "function"
            called_names = _extract_called_names(node, source_bytes, call_node_type)
            chunks.append(
                Chunk(
                    symbol_name=name,
                    symbol_type=symbol_type,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    content=content,
                    called_names=called_names,
                )
            )
            # Don't recurse into methods-of-a-class separately when we already
            # captured the whole class — keeps chunks at a sensible granularity.
            if symbol_type == "class":
                return
        for child in node.children:
            walk(child)

    walk(tree.root_node)

    # Whole file had no functions/classes (e.g. just constants/imports) — fall back
    if not chunks:
        return _fallback_chunks(source)

    return chunks
