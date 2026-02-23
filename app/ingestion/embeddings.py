"""
Embeddings - Google Gemini text-embedding-004
Wraps LangChain's GoogleGenerativeAIEmbeddings
"""
from functools import lru_cache
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import GOOGLE_API_KEY, GEMINI_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Returns a cached instance of Google Gemini embeddings.
    Uses text-embedding-004 model (768 dimensions).
    """
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not set. Please check your .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
        task_type="retrieval_document",  # Optimized for document retrieval
    )
    print(f"Embeddings initialized: {GEMINI_EMBEDDING_MODEL}")
    return embeddings


def get_query_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Returns embeddings configured for query encoding.
    Use this when embedding user queries and not documents.
    """
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not set. Please check your .env file.")

    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
        task_type="retrieval_query",
    )
