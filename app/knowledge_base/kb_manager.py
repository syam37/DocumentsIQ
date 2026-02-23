"""
Knowledge Base Manager
Manages master content, templates, and previous AI responses
"""
from typing import List, Optional, Dict
from pathlib import Path
from langchain.schema import Document
from app.config import (
    COLLECTION_MASTER_CONTENT,
    MASTER_CONTENT_DIR,
    GOOGLE_API_KEY,
    GEMINI_MODEL,
)
from app.vectorstore.chroma_store import (
    add_documents_to_store,
    get_retriever,
    get_vectorstore,
    get_collection_count,
)
from app.ingestion.document_loader import load_document, load_documents_from_dir
from app.ingestion.text_splitter import split_documents


# ─── Ingest Master Content ────────────────────────────────────────────────────

def ingest_master_content(file_paths: List[str]) -> Dict:
    """
    Ingest master content documents into the knowledge base.

    Args:
        file_paths: List of file paths to ingest

    Returns:
        Dict with ingestion status
    """
    all_docs = []
    for file_path in file_paths:
        docs = load_document(file_path)
        all_docs.extend(docs)

    if not all_docs:
        return {"status": "error", "message": "No documents could be loaded.", "count": 0}

    chunks = split_documents(all_docs)
    add_documents_to_store(chunks, COLLECTION_MASTER_CONTENT)

    return {
        "status": "success",
        "message": f"Ingested {len(all_docs)} pages as {len(chunks)} chunks into knowledge base.",
        "count": len(chunks),
    }


def ingest_master_content_from_dir() -> Dict:
    """Ingest all documents from the master_content directory."""
    docs = load_documents_from_dir(str(MASTER_CONTENT_DIR))
    if not docs:
        return {"status": "error", "message": "No documents found in master_content directory.", "count": 0}

    chunks = split_documents(docs)
    add_documents_to_store(chunks, COLLECTION_MASTER_CONTENT)

    return {
        "status": "success",
        "message": f"Ingested {len(docs)} pages as {len(chunks)} chunks.",
        "count": len(chunks),
    }


# ─── Save Previous Responses ──────────────────────────────────────────────────

def save_response_to_kb(
    query: str,
    response: str,
    metadata: Dict = None,
) -> bool:
    """
    Save a previous AI response to the knowledge base for future reference.

    Args:
        query: The original user query
        response: The AI response to save
        metadata: Optional additional metadata

    Returns:
        True if saved successfully
    """
    try:
        content = f"Query: {query}\n\nResponse:\n{response}"
        doc = Document(
            page_content=content,
            metadata={
                "source": "previous_response",
                "file_name": "AI Response",
                "query": query[:200],
                "type": "previous_response",
                **(metadata or {}),
            }
        )
        add_documents_to_store([doc], COLLECTION_MASTER_CONTENT)
        return True
    except Exception as e:
        print(f"Error saving response to KB: {e}")
        return False


# ─── Search Knowledge Base ────────────────────────────────────────────────────

def search_kb(
    query: str,
    k: int = 5,
) -> str:
    """
    Search the knowledge base for relevant content.

    Args:
        query: Search query
        k: Number of results to return

    Returns:
        Formatted search results as string
    """
    try:
        count = get_collection_count(COLLECTION_MASTER_CONTENT)
        if count == 0:
            return "Knowledge base is empty. Please upload master content documents first."

        retriever = get_retriever(COLLECTION_MASTER_CONTENT, k=k)
        docs = retriever.invoke(query)

        if not docs:
            return f"No relevant content found in knowledge base for: {query}"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("file_name", "Knowledge Base")
            doc_type = doc.metadata.get("type", "document")
            results.append(f"[KB Result {i} - {source} ({doc_type})]\n{doc.page_content}")

        return "\n\n---\n\n".join(results)
    except Exception as e:
        return f"Error searching knowledge base: {str(e)}"


# ─── Generate from KB ─────────────────────────────────────────────────────────

def generate_with_kb_context(
    query: str,
    additional_context: str = "",
) -> str:
    """
    Generate a response using knowledge base context + Gemini.

    Args:
        query: User query
        additional_context: Additional context to include

    Returns:
        Generated response
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    from app.config import TEMPERATURE, MAX_TOKENS

    kb_results = search_kb(query)

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,
        convert_system_message_to_human=True,
    )

    prompt = f"""You are a document intelligence assistant. Use the knowledge base content below to answer the query.

Knowledge Base Content:
{kb_results}

{f"Additional Context: {additional_context}" if additional_context else ""}

Query: {query}

Provide a comprehensive, well-structured response based on the knowledge base content."""

    response = llm.invoke(prompt)
    return response.content


# ─── KB Status ────────────────────────────────────────────────────────────────

def get_kb_status() -> Dict:
    """Get the current status of the knowledge base."""
    count = get_collection_count(COLLECTION_MASTER_CONTENT)
    return {
        "collection": COLLECTION_MASTER_CONTENT,
        "document_count": count,
        "status": "populated" if count > 0 else "empty",
        "master_content_dir": str(MASTER_CONTENT_DIR),
    }
