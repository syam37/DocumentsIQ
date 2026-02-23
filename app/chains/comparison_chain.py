"""
Comparison Chain - Document vs Document & Document vs Foundation Rules
Uses Gemini LLM for structured comparison analysis
"""
from typing import List, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema import Document
from app.config import GOOGLE_API_KEY, GEMINI_MODEL, TEMPERATURE, MAX_TOKENS
from app.vectorstore.chroma_store import get_retriever, get_foundation_rules_store
from app.chains.rag_chain import get_llm


# ─── Prompts ──────────────────────────────────────────────────────────────────

DOCUMENT_COMPARISON_PROMPT = """You are an expert contract analyst. Compare the following two documents thoroughly.

**Document A: {doc_a_name}**
{doc_a_content}

**Document B: {doc_b_name}**
{doc_b_content}

Provide a comprehensive comparison covering:

## 1. Executive Summary
Brief overview of key differences and similarities.

## 2. Structural Differences
How the documents are organized differently.

## 3. Key Term Differences
| Aspect | Document A | Document B |
|--------|-----------|-----------|
(Fill in the table with key terms, dates, amounts, obligations)

## 4. Clause-by-Clause Analysis
Highlight significant differences in:
- Payment terms
- Termination conditions
- Liability and indemnification
- Confidentiality
- Intellectual property
- Governing law

## 5. Risk Assessment
Which document is more favorable and why? What are the key risks in each?

## 6. Recommendations
What changes should be made to align the documents or reduce risk?

User's specific focus (if any): {user_query}"""


POLICY_CHECK_PROMPT = """You are a compliance expert. Check the following document against the company's foundation rules and policies.

**Document to Review:**
{document_content}

**Foundation Rules / Company Policies:**
{foundation_rules}

Provide a detailed compliance analysis:

## 1. Compliance Summary
Overall compliance status: COMPLIANT / PARTIALLY COMPLIANT / NON-COMPLIANT

## 2. Compliant Sections
List sections/clauses that align with company policies.

## 3. Non-Compliant Sections
List sections/clauses that violate or conflict with company policies, with specific references.

## 4. Missing Required Clauses
List any required clauses from the foundation rules that are absent in the document.

## 5. Risk Flags
Highlight high-risk areas that need immediate attention.

## 6. Recommended Changes
Specific changes needed to bring the document into compliance.

User's specific concern (if any): {user_query}"""


# ─── Document Comparison ──────────────────────────────────────────────────────

def compare_documents(
    doc_a_content: str,
    doc_b_content: str,
    doc_a_name: str = "Document A",
    doc_b_name: str = "Document B",
    user_query: str = "",
) -> str:
    """
    Compare two documents and return a structured analysis.

    Args:
        doc_a_content: Full text of document A
        doc_b_content: Full text of document B
        doc_a_name: Name/label for document A
        doc_b_name: Name/label for document B
        user_query: Optional specific focus area from user

    Returns:
        Structured comparison analysis as string
    """
    llm = get_llm(temperature=0.0)

    # Truncate to avoid token limits (Gemini 1.5 Pro supports 1M tokens)
    max_chars = 40000
    doc_a_truncated = doc_a_content[:max_chars]
    doc_b_truncated = doc_b_content[:max_chars]

    prompt = DOCUMENT_COMPARISON_PROMPT.format(
        doc_a_name=doc_a_name,
        doc_a_content=doc_a_truncated,
        doc_b_name=doc_b_name,
        doc_b_content=doc_b_truncated,
        user_query=user_query or "Provide a comprehensive comparison.",
    )

    response = llm.invoke(prompt)
    return response.content


def compare_documents_from_vectorstore(
    query: str,
    collection_name_a: str,
    collection_name_b: str,
    k: int = 8,
) -> str:
    """
    Compare documents by retrieving relevant chunks from two collections.
    Useful when documents are already indexed in ChromaDB.
    """
    retriever_a = get_retriever(collection_name_a, k=k)
    retriever_b = get_retriever(collection_name_b, k=k)

    docs_a = retriever_a.invoke(query)
    docs_b = retriever_b.invoke(query)

    content_a = "\n\n".join([d.page_content for d in docs_a])
    content_b = "\n\n".join([d.page_content for d in docs_b])

    name_a = docs_a[0].metadata.get("file_name", collection_name_a) if docs_a else collection_name_a
    name_b = docs_b[0].metadata.get("file_name", collection_name_b) if docs_b else collection_name_b

    return compare_documents(content_a, content_b, name_a, name_b, query)


# ─── Policy / Foundation Rules Check ─────────────────────────────────────────

def check_against_foundation_rules(
    document_content: str,
    user_query: str = "",
    k: int = 10,
) -> str:
    """
    Check a document against foundation rules stored in ChromaDB.

    Args:
        document_content: Full text of the document to check
        user_query: Optional specific compliance concern
        k: Number of relevant rules to retrieve

    Returns:
        Compliance analysis as string
    """
    llm = get_llm(temperature=0.0)

    # Retrieve relevant foundation rules
    try:
        rules_store = get_foundation_rules_store()
        rules_retriever = rules_store.as_retriever(search_kwargs={"k": k})
        relevant_rules = rules_retriever.invoke(
            user_query or "compliance requirements obligations restrictions"
        )
        foundation_rules_text = "\n\n".join([
            f"[Rule from: {d.metadata.get('file_name', 'Policy Doc')}]\n{d.page_content}"
            for d in relevant_rules
        ])
    except Exception as e:
        foundation_rules_text = f"No foundation rules loaded yet. Please upload policy documents first. Error: {e}"

    prompt = POLICY_CHECK_PROMPT.format(
        document_content=document_content[:40000],
        foundation_rules=foundation_rules_text,
        user_query=user_query or "Check for general compliance.",
    )

    response = llm.invoke(prompt)
    return response.content


def check_document_against_rules_direct(
    document_content: str,
    rules_content: str,
    user_query: str = "",
) -> str:
    """
    Check document against directly provided rules text.
    Use when rules are not yet in ChromaDB.
    """
    llm = get_llm(temperature=0.0)

    prompt = POLICY_CHECK_PROMPT.format(
        document_content=document_content[:40000],
        foundation_rules=rules_content[:20000],
        user_query=user_query or "Check for general compliance.",
    )

    response = llm.invoke(prompt)
    return response.content
