"""
LangGraph ReAct Agent Tools
Tools: document_search, compare_documents, check_compliance,
       google_search, extract_segments, competitor_analysis
"""
from typing import Optional
from langchain.tools import tool
from langchain.schema import Document
from app.config import (
    COLLECTION_CONTRACTS,
    COLLECTION_MASTER_CONTENT,
    COLLECTION_COMPETITORS,
    COLLECTION_FOUNDATION_RULES,
)


# ─── Tool 1: Document Search ──────────────────────────────────────────────────

@tool
def document_search(query: str, collection: str = "contracts") -> str:
    """
    Search for relevant information in uploaded documents.
    Use this to find specific clauses, terms, or information in contracts.

    Args:
        query: The search query or question
        collection: Which collection to search - 'contracts', 'master_content',
                   'competitors', or 'foundation_rules'
    """
    from app.vectorstore.chroma_store import get_retriever

    collection_map = {
        "contracts": COLLECTION_CONTRACTS,
        "master_content": COLLECTION_MASTER_CONTENT,
        "competitors": COLLECTION_COMPETITORS,
        "foundation_rules": COLLECTION_FOUNDATION_RULES,
    }
    collection_name = collection_map.get(collection.lower(), COLLECTION_CONTRACTS)

    try:
        retriever = get_retriever(collection_name, k=5)
        docs = retriever.invoke(query)
        if not docs:
            return f"No relevant documents found in '{collection}' for query: {query}"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("file_name", "Unknown")
            page = doc.metadata.get("page", "?")
            results.append(f"[Result {i} - {source}, Page {page}]\n{doc.page_content}")

        return "\n\n---\n\n".join(results)
    except Exception as e:
        return f"Error searching documents: {str(e)}"


# ─── Tool 2: Extract Key Segments ─────────────────────────────────────────────

@tool
def extract_key_segments(document_query: str) -> str:
    """
    Extract key segments and important clauses from uploaded contract documents.
    Use this to get a structured summary of important terms, dates, parties, and obligations.

    Args:
        document_query: What to extract or which document to analyze
    """
    from app.vectorstore.chroma_store import get_retriever
    from app.chains.rag_chain import extract_key_segments as _extract

    try:
        retriever = get_retriever(COLLECTION_CONTRACTS, k=10)
        docs = retriever.invoke(document_query)
        if not docs:
            return "No contract documents found. Please upload documents first."

        combined_text = "\n\n".join([d.page_content for d in docs])
        return _extract(combined_text)
    except Exception as e:
        return f"Error extracting segments: {str(e)}"


# ─── Tool 3: Compare Documents ────────────────────────────────────────────────

@tool
def compare_two_documents(query: str) -> str:
    """
    Compare documents from the contracts collection against each other.
    Use this when asked to compare, contrast, or find differences between documents.

    Args:
        query: What aspects to compare or which documents to compare
    """
    from app.chains.comparison_chain import compare_documents_from_vectorstore

    try:
        return compare_documents_from_vectorstore(
            query=query,
            collection_name_a=COLLECTION_CONTRACTS,
            collection_name_b=COLLECTION_MASTER_CONTENT,
        )
    except Exception as e:
        return f"Error comparing documents: {str(e)}"


# ─── Tool 4: Check Compliance ─────────────────────────────────────────────────

@tool
def check_compliance(document_query: str) -> str:
    """
    Check if a document complies with company foundation rules and policies.
    Use this when asked about compliance, policy violations, or rule checks.

    Args:
        document_query: The document or clause to check for compliance
    """
    from app.vectorstore.chroma_store import get_retriever
    from app.chains.comparison_chain import check_against_foundation_rules

    try:
        retriever = get_retriever(COLLECTION_CONTRACTS, k=8)
        docs = retriever.invoke(document_query)
        if not docs:
            return "No contract documents found. Please upload documents first."

        document_content = "\n\n".join([d.page_content for d in docs])
        return check_against_foundation_rules(document_content, document_query)
    except Exception as e:
        return f"Error checking compliance: {str(e)}"


# ─── Tool 5: Google Search ────────────────────────────────────────────────────

@tool
def google_search(query: str) -> str:
    """
    Search Google for current information, legal precedents, market data,
    or any external information needed to answer the user's question.

    Args:
        query: The search query
    """
    from app.utils.google_search import search_web

    try:
        return search_web(query)
    except Exception as e:
        return f"Error performing Google search: {str(e)}"


# ─── Tool 6: Competitor Analysis ─────────────────────────────────────────────

@tool
def analyze_competitors(query: str) -> str:
    """
    Analyze competitor documents and compare against our company's documents.
    Use this when asked about competitive positioning, market comparison, or competitor terms.

    Args:
        query: What competitive aspects to analyze
    """
    from app.chains.competitor_chain import analyze_competitors_from_vectorstore

    try:
        return analyze_competitors_from_vectorstore(query)
    except Exception as e:
        return f"Error analyzing competitors: {str(e)}"


# ─── Tool 7: Knowledge Base Search ───────────────────────────────────────────

@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for master content, templates, and previous responses.
    Use this to find standard clauses, templates, or historical analysis.

    Args:
        query: What to search for in the knowledge base
    """
    from app.knowledge_base.kb_manager import search_kb

    try:
        return search_kb(query)
    except Exception as e:
        return f"Error searching knowledge base: {str(e)}"


# ─── All Tools List ───────────────────────────────────────────────────────────

ALL_TOOLS = [
    document_search,
    extract_key_segments,
    compare_two_documents,
    check_compliance,
    google_search,
    analyze_competitors,
    search_knowledge_base,
]
