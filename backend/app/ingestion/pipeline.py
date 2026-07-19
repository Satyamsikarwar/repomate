import os
import stat
import shutil
import logging

import git

from config import settings
from db import SessionLocal, Repo, CodeChunk
from ingestion.chunker import chunk_file
from ingestion.embedder import embed_texts

logger = logging.getLogger(__name__)

# Extensions we bother chunking. Everything else is skipped for now —
# this is a code-understanding tool, not a general file indexer.
_SUPPORTED_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".md"}

# Directories we never want to walk into.
_SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".mypy_cache"}

_EMBED_BATCH_SIZE = 32


def _remove_readonly(func, path, _exc_info):
    """
    shutil.rmtree error handler.

    Git marks files under .git/objects/pack/ as read-only. On Windows this
    makes os.remove() raise PermissionError (WinError 5) instead of silently
    succeeding like it would on Linux/Mac. Clear the read-only bit and retry.
    """
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _clone_repo(source_url: str, repo_name: str, branch_name: str) -> str:
    local_path = os.path.join(settings.repo_clone_dir, repo_name)
    if os.path.exists(local_path):
        logger.info(f"Existing clone found at {local_path}, removing before re-clone")
        shutil.rmtree(local_path, onerror=_remove_readonly)
    os.makedirs(settings.repo_clone_dir, exist_ok=True)

    clone_url = source_url
    if settings.github_pat and source_url.startswith("https://github.com/"):
        clone_url = source_url.replace(
            "https://github.com/", f"https://{settings.github_pat}@github.com/"
        )

    logger.info(f"Cloning {source_url} -> {local_path}")
    git.Repo.clone_from(url=clone_url, to_path=local_path, branch=branch_name, depth=1)
    logger.info(f"Clone complete: {local_path}")
    return local_path


def _iter_source_files(root: str):
    found = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for filename in filenames:
            ext = os.path.splitext(filename)[1]
            if ext in _SUPPORTED_EXTENSIONS:
                found += 1
                yield os.path.join(dirpath, filename)
    logger.info(f"File walk complete: {found} supported source files found under {root}")


def ingest_repo(source_url: str, repo_name: str,branch_name:str) -> dict:
    """
    Clone the repo, chunk every supported source file at function/class
    granularity, embed each chunk, and store it. Returns a small summary dict.

    This runs synchronously for now (fine for small/medium repos). Once we
    add the background worker (Celery/RQ), this same function becomes the
    task body — no rewrite needed.
    """
    session = SessionLocal()
    try:
        repo = session.query(Repo).filter_by(name=repo_name).one_or_none()
        if repo is None:
            logger.info(f"New repo record: {repo_name}")
            repo = Repo(name=repo_name, source_url=source_url, local_path="", status="ingesting")
            session.add(repo)
        else:
            logger.info(f"Re-ingesting existing repo: {repo_name} (dropping old chunks)")
            repo.status = "ingesting"
            deleted = session.query(CodeChunk).filter_by(repo_id=repo.id).delete()
            logger.info(f"Deleted {deleted} old chunks for {repo_name}")
        session.commit()

        local_path = _clone_repo(source_url, repo_name, branch_name)
        repo.local_path = local_path
        session.commit()

        pending_texts: list[str] = []
        pending_chunks: list[CodeChunk] = []
        total_chunks = 0
        batch_number = 0

        def flush():
            nonlocal pending_texts, pending_chunks, total_chunks, batch_number
            if not pending_texts:
                return
            batch_number += 1
            logger.debug(f"Embedding batch #{batch_number} ({len(pending_texts)} chunks)")
            vectors = embed_texts(pending_texts)
            for chunk_obj, vector in zip(pending_chunks, vectors):
                chunk_obj.embedding = vector
                session.add(chunk_obj)
            session.commit()
            total_chunks += len(pending_chunks)
            logger.info(f"Flushed batch #{batch_number}: {len(pending_chunks)} chunks (running total: {total_chunks})")
            pending_texts, pending_chunks = [], []

        files_seen = 0
        files_skipped = 0

        for file_path in _iter_source_files(local_path):
            rel_path = os.path.relpath(file_path, local_path)
            files_seen += 1
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    source = f.read()
            except OSError as e:
                files_skipped += 1
                logger.warning(f"Skipping unreadable file {rel_path}: {e}")
                continue

            file_chunks = chunk_file(rel_path, source)
            logger.debug(
                f"{rel_path}: {len(file_chunks)} chunk(s) "
                f"[{', '.join(f'{c.symbol_type}:{c.symbol_name}' for c in file_chunks[:5])}"
                f"{' ...' if len(file_chunks) > 5 else ''}]"
            )

            for chunk in file_chunks:
                pending_chunks.append(
                    CodeChunk(
                        repo_id=repo.id,
                        file_path=rel_path,
                        symbol_name=chunk.symbol_name,
                        symbol_type=chunk.symbol_type,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        content=chunk.content,
                        called_names=chunk.called_names,
                        embedding=[],  # filled in during flush()
                    )
                )
                pending_texts.append(chunk.content)

                if len(pending_texts) >= _EMBED_BATCH_SIZE:
                    flush()

        flush()

        logger.info(
            f"Ingestion summary for {repo_name}: "
            f"{files_seen} files processed, {files_skipped} skipped, {total_chunks} total chunks"
        )

        repo.status = "ready"
        session.commit()
        return {"repo_name": repo_name, "status": "ready", "total_chunks": total_chunks}

    except Exception as e:
        logger.exception(f"Ingestion failed for repo_name={repo_name}")
        session.rollback()
        repo = session.query(Repo).filter_by(name=repo_name).one_or_none()
        if repo:
            repo.status = "failed"
            session.commit()
        raise e
    finally:
        session.close()
