"""
Observability - Langfuse integration for LLM tracing and monitoring
Tracks all LLM calls, tool usage, and agent steps
"""
import os
import functools
from typing import Optional, Callable, Any
from app.config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST


# ─── Langfuse Client ──────────────────────────────────────────────────────────

_langfuse_client = None
_langfuse_enabled = False


def init_langfuse():
    """Initialize Langfuse client if credentials are configured."""
    global _langfuse_client, _langfuse_enabled

    if not LANGFUSE_PUBLIC_KEY or not LANGFUSE_SECRET_KEY:
        print("Langfuse not configured. Observability disabled.")
        _langfuse_enabled = False
        return None

    try:
        from langfuse import Langfuse
        _langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
        _langfuse_enabled = True
        print(f"Langfuse observability enabled. Host: {LANGFUSE_HOST}")
        return _langfuse_client
    except ImportError:
        print("Langfuse package not installed. Run: pip install langfuse")
        _langfuse_enabled = False
        return None
    except Exception as e:
        print(f"Langfuse initialization failed: {e}")
        _langfuse_enabled = False
        return None


def get_langfuse():
    """Get the Langfuse client instance."""
    global _langfuse_client
    if _langfuse_client is None:
        init_langfuse()
    return _langfuse_client


def is_enabled() -> bool:
    """Check if Langfuse observability is enabled."""
    return _langfuse_enabled


# ─── Tracing Helpers ──────────────────────────────────────────────────────────

def trace_query(
    query: str,
    response: str,
    operation: str = "query",
    metadata: dict = None,
    user_id: str = None,
    session_id: str = None,
):
    """
    Trace a query-response pair in Langfuse.

    Args:
        query: User's input query
        response: AI's response
        operation: Type of operation (query, compare, extract, etc.)
        metadata: Additional metadata to log
        user_id: Optional user identifier
        session_id: Optional session identifier
    """
    if not _langfuse_enabled:
        return

    try:
        client = get_langfuse()
        if client:
            trace = client.trace(
                name=f"documentsiq_{operation}",
                input=query,
                output=response,
                metadata=metadata or {},
                user_id=user_id,
                session_id=session_id,
                tags=["documentsiq", operation],
            )
            return trace
    except Exception as e:
        print(f"Langfuse trace error: {e}")


def trace_document_ingestion(
    file_name: str,
    num_chunks: int,
    collection: str,
    metadata: dict = None,
):
    """Trace document ingestion events."""
    if not _langfuse_enabled:
        return

    try:
        client = get_langfuse()
        if client:
            client.trace(
                name="document_ingestion",
                input=file_name,
                output=f"Ingested {num_chunks} chunks into {collection}",
                metadata={
                    "file_name": file_name,
                    "num_chunks": num_chunks,
                    "collection": collection,
                    **(metadata or {}),
                },
                tags=["documentsiq", "ingestion"],
            )
    except Exception as e:
        print(f"Langfuse ingestion trace error: {e}")


def get_langfuse_callback():
    """
    Get LangChain callback handler for Langfuse.
    Use this to automatically trace LangChain chains.
    """
    if not _langfuse_enabled:
        return None

    try:
        from langfuse.callback import CallbackHandler
        client = get_langfuse()
        if client:
            return CallbackHandler(
                public_key=LANGFUSE_PUBLIC_KEY,
                secret_key=LANGFUSE_SECRET_KEY,
                host=LANGFUSE_HOST,
            )
    except ImportError:
        print("Langfuse callback not available.")
    except Exception as e:
        print(f"Langfuse callback error: {e}")
    return None


# ─── Decorator ────────────────────────────────────────────────────────────────

def observe(operation_name: str = None):
    """
    Decorator to automatically trace function calls in Langfuse.

    Usage:
        @observe("document_comparison")
        def compare_documents(doc_a, doc_b):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            op_name = operation_name or func.__name__
            result = func(*args, **kwargs)
            if _langfuse_enabled and isinstance(result, str):
                query_str = str(args[0]) if args else str(kwargs)
                trace_query(
                    query=query_str[:500],
                    response=result[:500],
                    operation=op_name,
                )
            return result
        return wrapper
    return decorator


# ─── Initialize on import ─────────────────────────────────────────────────────
init_langfuse()
