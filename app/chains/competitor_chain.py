"""
Competitor Analysis Chain
Multi-index structured RAG for competitor document analysis
"""
from typing import List, Dict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
from app.config import GOOGLE_API_KEY, GEMINI_MODEL, COLLECTION_COMPETITORS, COLLECTION_CONTRACTS
from app.vectorstore.chroma_store import get_retriever, get_vectorstore
from app.chains.rag_chain import get_llm


# ─── Prompts ──────────────────────────────────────────────────────────────────

COMPETITOR_ANALYSIS_PROMPT = """You are a strategic business analyst specializing in contract and document intelligence.

Analyze the following competitor documents compared to our company's documents.

**Our Company's Document(s):**
{our_content}

**Competitor Document(s):**
{competitor_content}

**Analysis Focus:** {user_query}

Provide a comprehensive competitive analysis:

## 1. Executive Summary
Key competitive insights at a glance.

## 2. Competitive Positioning
How our terms/offerings compare to competitors.

## 3. Detailed Comparison
| Aspect | Our Company | Competitor |
|--------|------------|-----------|
(Fill in key terms, pricing, conditions, obligations)

## 4. Competitor Advantages
Areas where competitors have more favorable terms or better positioning.

## 5. Our Advantages
Areas where we have stronger terms or better positioning.

## 6. Market Intelligence
Insights about competitor strategy based on their document terms.

## 7. Strategic Recommendations
Specific actions to improve our competitive position:
- Short-term adjustments
- Long-term strategic changes

## 8. Risk Assessment
Competitive risks identified from this analysis."""


MULTI_COMPETITOR_PROMPT = """You are a strategic analyst. Compare our company's position against multiple competitors.

**Our Company:**
{our_content}

**Competitor Analysis:**
{competitors_content}

**Focus Area:** {user_query}

Provide:
## 1. Market Overview
Overall competitive landscape based on the documents.

## 2. Competitive Matrix
Rank all parties across key dimensions.

## 3. Best Practices Identified
What are the best terms/practices across all documents?

## 4. Our Gaps
Where do we fall behind the competition?

## 5. Strategic Recommendations
Priority actions to strengthen our competitive position."""


# ─── Single Competitor Analysis ───────────────────────────────────────────────

def analyze_competitor(
    our_content: str,
    competitor_content: str,
    user_query: str = "",
    our_name: str = "Our Company",
    competitor_name: str = "Competitor",
) -> str:
    """
    Analyze a single competitor's document against ours.

    Args:
        our_content: Our company's document text
        competitor_content: Competitor's document text
        user_query: Specific analysis focus
        our_name: Label for our company
        competitor_name: Label for competitor

    Returns:
        Competitive analysis as string
    """
    llm = get_llm(temperature=0.1)

    prompt = COMPETITOR_ANALYSIS_PROMPT.format(
        our_content=our_content[:35000],
        competitor_content=competitor_content[:35000],
        user_query=user_query or "Provide a comprehensive competitive analysis.",
    )

    response = llm.invoke(prompt)
    return response.content


def analyze_competitors_from_vectorstore(
    query: str,
    k: int = 8,
) -> str:
    """
    Analyze competitors using documents stored in ChromaDB.
    Retrieves from both contracts (ours) and competitors collections.
    """
    # Get our documents
    try:
        our_retriever = get_retriever(COLLECTION_CONTRACTS, k=k)
        our_docs = our_retriever.invoke(query)
        our_content = "\n\n".join([
            f"[Page {d.metadata.get('page', '?')} of {d.metadata.get('file_name', 'Our Doc')}]\n{d.page_content}"
            for d in our_docs
        ])
    except Exception:
        our_content = "No company documents loaded yet."

    # Get competitor documents
    try:
        comp_retriever = get_retriever(COLLECTION_COMPETITORS, k=k)
        comp_docs = comp_retriever.invoke(query)
        competitor_content = "\n\n".join([
            f"[Page {d.metadata.get('page', '?')} of {d.metadata.get('file_name', 'Competitor Doc')}]\n{d.page_content}"
            for d in comp_docs
        ])
    except Exception:
        competitor_content = "No competitor documents loaded yet."

    return analyze_competitor(our_content, competitor_content, query)


def analyze_multiple_competitors(
    our_content: str,
    competitors: Dict[str, str],
    user_query: str = "",
) -> str:
    """
    Analyze multiple competitors at once.

    Args:
        our_content: Our company's document text
        competitors: Dict of {competitor_name: document_text}
        user_query: Specific analysis focus

    Returns:
        Multi-competitor analysis as string
    """
    llm = get_llm(temperature=0.1)

    # Format competitor content
    competitors_text = ""
    for name, content in competitors.items():
        competitors_text += f"\n\n### {name}\n{content[:15000]}"

    prompt = MULTI_COMPETITOR_PROMPT.format(
        our_content=our_content[:25000],
        competitors_content=competitors_text,
        user_query=user_query or "Provide a comprehensive multi-competitor analysis.",
    )

    response = llm.invoke(prompt)
    return response.content


def extract_competitor_insights(
    competitor_content: str,
    focus_areas: List[str] = None,
) -> str:
    """
    Extract key insights from a competitor document.

    Args:
        competitor_content: Competitor document text
        focus_areas: Specific areas to focus on

    Returns:
        Extracted insights as string
    """
    llm = get_llm(temperature=0.0)

    areas = focus_areas or [
        "pricing and payment terms",
        "service level agreements",
        "termination conditions",
        "liability caps",
        "intellectual property",
        "data privacy",
    ]

    areas_str = "\n".join([f"- {area}" for area in areas])

    prompt = f"""Extract key competitive intelligence from this competitor document.

Focus on:
{areas_str}

Competitor Document:
{competitor_content[:40000]}

Provide structured insights for each focus area, highlighting anything unusual or strategically significant."""

    response = llm.invoke(prompt)
    return response.content
