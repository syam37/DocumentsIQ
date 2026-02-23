"""
Conversational RAG Chain
History-aware retriever + Gemini LLM for document Q&A
"""
from typing import List, Tuple, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.schema import Document
from app.config import GOOGLE_API_KEY, GEMINI_MODEL, TEMPERATURE, MAX_TOKENS
from app.vectorstore.chroma_store import get_retriever


# ─── LLM ──────────────────────────────────────────────────────────────────────

def get_llm(temperature: float = TEMPERATURE) -> ChatGoogleGenerativeAI:
    """Get Gemini LLM instance."""
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=temperature,
        max_output_tokens=MAX_TOKENS,
        convert_system_message_to_human=True,
    )


# ─── Prompts ──────────────────────────────────────────────────────────────────

CONTEXTUALIZE_Q_SYSTEM_PROMPT = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""

QA_SYSTEM_PROMPT = """You are an expert contract and document analyst for DocumentsIQ. \
Use the following retrieved document context to answer the user's question accurately and thoroughly.

Guidelines:
- Extract and cite specific clauses, sections, or terms from the documents
- If comparing documents, highlight key differences and similarities
- If information is not found in the context, clearly state that
- Use structured formatting (bullet points, numbered lists) for clarity
- Always reference the source document and page number when available

Context:
{context}"""


# ─── Chain Builder ────────────────────────────────────────────────────────────

def build_rag_chain(collection_name: str, k: int = 5):
    """
    Build a history-aware conversational RAG chain.

    Args:
        collection_name: ChromaDB collection to retrieve from
        k: Number of documents to retrieve

    Returns:
        A retrieval chain that accepts {input, chat_history}
    """
    llm = get_llm()
    retriever = get_retriever(collection_name, k=k)

    # Step 1: Contextualize question based on chat history
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Step 2: Answer question using retrieved context
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", QA_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # Step 3: Combine into full RAG chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    return rag_chain


# ─── Chat History Helper ──────────────────────────────────────────────────────

def format_chat_history(history: List[Tuple[str, str]]) -> List:
    """
    Convert list of (human, ai) tuples to LangChain message objects.

    Args:
        history: List of (human_message, ai_message) tuples

    Returns:
        List of HumanMessage and AIMessage objects
    """
    messages = []
    for human_msg, ai_msg in history:
        messages.append(HumanMessage(content=human_msg))
        messages.append(AIMessage(content=ai_msg))
    return messages


# ─── Main Query Function ──────────────────────────────────────────────────────

def query_documents(
    question: str,
    collection_name: str,
    chat_history: List[Tuple[str, str]] = None,
    k: int = 5,
) -> dict:
    """
    Query documents using conversational RAG.

    Args:
        question: User's question
        collection_name: ChromaDB collection to search
        chat_history: List of (human, ai) message tuples
        k: Number of documents to retrieve

    Returns:
        dict with 'answer' and 'source_documents'
    """
    if chat_history is None:
        chat_history = []

    rag_chain = build_rag_chain(collection_name, k=k)
    formatted_history = format_chat_history(chat_history)

    result = rag_chain.invoke({
        "input": question,
        "chat_history": formatted_history,
    })

    return {
        "answer": result.get("answer", "No answer generated."),
        "source_documents": result.get("context", []),
        "question": question,
    }


def extract_key_segments(
    document_text: str,
    extraction_prompt: str = None,
) -> str:
    """
    Extract key segments from a document using Gemini directly.
    Used for the 'Extract Key Segments' feature.
    """
    llm = get_llm(temperature=0.0)

    prompt = extraction_prompt or """Analyze this contract/document and extract the following key segments:

1. **Parties Involved** - Names and roles of all parties
2. **Key Dates** - Effective date, expiration date, deadlines
3. **Financial Terms** - Payment amounts, fees, penalties
4. **Obligations & Responsibilities** - What each party must do
5. **Termination Clauses** - Conditions for ending the agreement
6. **Confidentiality & IP** - Data protection and intellectual property terms
7. **Governing Law** - Jurisdiction and dispute resolution
8. **Key Risks** - Unusual or potentially problematic clauses

Document:
{document_text}

Provide a structured, detailed extraction."""

    response = llm.invoke(prompt.format(document_text=document_text[:50000]))
    return response.content
