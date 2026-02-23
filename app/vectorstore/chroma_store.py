"""
ChromaDB Vector Store Manager
Handles creation, retrieval, and management of vector collections
"""
from typing import List, Optional
from langchain.schema import Document
from langchain_chroma import Chroma
from app.ingestion.embeddings import get_embeddings
from app.config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_CONTRACTS,
    COLLECTION_MASTER_CONTENT,
    COLLECTION_COMPETITORS,
    COLLECTION_FOUNDATION_RULES,
)


def get_vectorstore(collection_name: str) -> Chroma:
    """
    Get or create a ChromaDB vector store for a given collection.
    Persists data to disk at CHROMA_PERSIST_DIR.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    return vectorstore


def add_documents_to_store(
    documents: List[Document],
    collection_name: str,
) -> Chroma:
    """
    Add documents to a ChromaDB collection.
    Creates the collection if it doesn't exist.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    print(f"Added {len(documents)} chunks to collection: '{collection_name}'")
    return vectorstore


def get_retriever(
    collection_name: str,
    k: int = 5,
    search_type: str = "similarity",
):
    """
    Get a retriever from a ChromaDB collection.

    Args:
        collection_name: Name of the ChromaDB collection
        k: Number of documents to retrieve
        search_type: 'similarity' or 'mmr' (Maximal Marginal Relevance)
    """
    vectorstore = get_vectorstore(collection_name)
    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )
    return retriever


def delete_collection(collection_name: str) -> bool:
    """Delete a ChromaDB collection."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        client.delete_collection(collection_name)
        print(f"Deleted collection: '{collection_name}'")
        return True
    except Exception as e:
        print(f"Error deleting collection '{collection_name}': {e}")
        return False


def list_collections() -> List[str]:
    """List all existing ChromaDB collections."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        collections = client.list_collections()
        return [col.name for col in collections]
    except Exception as e:
        print(f"Error listing collections: {e}")
        return []


def get_collection_count(collection_name: str) -> int:
    """Get the number of documents in a collection."""
    try:
        vectorstore = get_vectorstore(collection_name)
        return vectorstore._collection.count()
    except Exception as e:
        print(f"Error getting count for '{collection_name}': {e}")
        return 0


# ─── Convenience accessors ────────────────────────────────────────────────────

def get_contracts_store() -> Chroma:
    return get_vectorstore(COLLECTION_CONTRACTS)

def get_master_content_store() -> Chroma:
    return get_vectorstore(COLLECTION_MASTER_CONTENT)

def get_competitors_store() -> Chroma:
    return get_vectorstore(COLLECTION_COMPETITORS)

def get_foundation_rules_store() -> Chroma:
    return get_vectorstore(COLLECTION_FOUNDATION_RULES)
