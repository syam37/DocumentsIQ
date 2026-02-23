"""
Google Search Utility using Serper API
Provides web search capability for the ReAct agent
"""
import json
import requests
from typing import List, Dict, Optional
from app.config import SERPER_API_KEY


SERPER_ENDPOINT = "https://google.serper.dev/search"


def search_web(
    query: str,
    num_results: int = 5,
    search_type: str = "search",
) -> str:
    """
    Search Google using Serper API.

    Args:
        query: Search query string
        num_results: Number of results to return
        search_type: 'search' for web, 'news' for news results

    Returns:
        Formatted search results as string
    """
    if not SERPER_API_KEY:
        return "Google Search is not configured. Please set SERPER_API_KEY in your .env file."

    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "q": query,
        "num": num_results,
        "gl": "us",
        "hl": "en",
    }

    try:
        response = requests.post(
            SERPER_ENDPOINT,
            headers=headers,
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        return _format_search_results(data, query)
    except requests.exceptions.Timeout:
        return f"Search timed out for query: {query}"
    except requests.exceptions.RequestException as e:
        return f"Search error: {str(e)}"
    except Exception as e:
        return f"Unexpected error during search: {str(e)}"


def _format_search_results(data: Dict, query: str) -> str:
    """Format Serper API response into readable text."""
    results = []
    results.append(f"Search Results for: '{query}'\n{'='*50}")

    # Answer box (direct answer)
    if "answerBox" in data:
        answer_box = data["answerBox"]
        answer = answer_box.get("answer") or answer_box.get("snippet", "")
        if answer:
            results.append(f"\nDirect Answer:\n{answer}")

    # Knowledge graph
    if "knowledgeGraph" in data:
        kg = data["knowledgeGraph"]
        title = kg.get("title", "")
        description = kg.get("description", "")
        if title or description:
            results.append(f"\nKnowledge Graph: {title}\n{description}")

    # Organic results
    organic = data.get("organic", [])
    if organic:
        results.append("\nTop Results:")
        for i, result in enumerate(organic[:5], 1):
            title = result.get("title", "No title")
            link = result.get("link", "")
            snippet = result.get("snippet", "No description")
            results.append(f"\n{i}. {title}\n   URL: {link}\n   {snippet}")

    # News results
    news = data.get("news", [])
    if news:
        results.append("\nRecent News:")
        for i, item in enumerate(news[:3], 1):
            title = item.get("title", "No title")
            link = item.get("link", "")
            snippet = item.get("snippet", "")
            date = item.get("date", "")
            results.append(f"\n{i}. {title} ({date})\n   URL: {link}\n   {snippet}")

    if len(results) <= 1:
        return f"No results found for: {query}"

    return "\n".join(results)


def search_legal_precedents(query: str) -> str:
    """Search for legal precedents and case law."""
    legal_query = f"legal precedent case law {query}"
    return search_web(legal_query, num_results=5)


def search_market_data(query: str) -> str:
    """Search for market data and industry benchmarks."""
    market_query = f"market data industry benchmark {query}"
    return search_web(market_query, num_results=5)


def search_news(query: str) -> str:
    """Search for recent news related to a topic."""
    return search_web(query, num_results=5, search_type="news")
