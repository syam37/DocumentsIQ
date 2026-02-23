"""
LangGraph ReAct Agent
Agentic flow with memory checkpointer and all DocumentsIQ tools
"""
from typing import List, Tuple, Optional, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict
from app.config import GOOGLE_API_KEY, GEMINI_MODEL, TEMPERATURE, MAX_TOKENS
from app.agents.tools import ALL_TOOLS


# ─── Agent State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """State for the ReAct agent graph."""
    messages: Annotated[List[BaseMessage], add_messages]


# ─── System Prompt ────────────────────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """You are DocumentsIQ, an expert AI assistant specializing in contract and document intelligence.

You have access to the following tools:
- **document_search**: Search uploaded contracts and documents for specific information
- **extract_key_segments**: Extract key clauses, parties, dates, and obligations from contracts
- **compare_two_documents**: Compare documents to find differences and similarities
- **check_compliance**: Check if documents comply with company foundation rules
- **google_search**: Search the web for legal precedents, market data, or external information
- **analyze_competitors**: Analyze competitor documents vs our company's documents
- **search_knowledge_base**: Search master content, templates, and previous analyses

Guidelines:
1. Always use tools to ground your answers in actual document content
2. Cite specific sources (document name, page number) when referencing content
3. For complex queries, break them down and use multiple tools
4. Be precise and structured in your responses
5. Flag any legal risks or compliance issues you identify
6. If documents haven't been uploaded yet, guide the user to upload them first

Always think step-by-step before using tools."""


# ─── LLM with Tools ───────────────────────────────────────────────────────────

def get_agent_llm() -> ChatGoogleGenerativeAI:
    """Get Gemini LLM bound with all tools."""
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,
        convert_system_message_to_human=True,
    )
    return llm.bind_tools(ALL_TOOLS)


# ─── Agent Node ───────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> AgentState:
    """Main agent node - calls LLM with tools."""
    llm_with_tools = get_agent_llm()

    # Prepend system message if not already present
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)] + list(messages)

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# ─── Graph Builder ────────────────────────────────────────────────────────────

def build_agent_graph() -> StateGraph:
    """
    Build the LangGraph ReAct agent graph.

    Graph flow:
    agent_node -> tools_condition -> tool_node (if tools called) -> agent_node
                                  -> END (if no tools called)
    """
    # Initialize graph
    graph_builder = StateGraph(AgentState)

    # Add nodes
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(tools=ALL_TOOLS))

    # Set entry point
    graph_builder.set_entry_point("agent")

    # Add conditional edges
    graph_builder.add_conditional_edges(
        "agent",
        tools_condition,  # Routes to "tools" if tool calls present, else END
    )

    # After tools, go back to agent
    graph_builder.add_edge("tools", "agent")

    return graph_builder


# ─── Compiled Agent ───────────────────────────────────────────────────────────

# Memory checkpointer for conversation persistence
_memory = MemorySaver()
_agent_graph = None


def get_agent():
    """Get or create the compiled agent graph with memory."""
    global _agent_graph
    if _agent_graph is None:
        graph_builder = build_agent_graph()
        _agent_graph = graph_builder.compile(checkpointer=_memory)
    return _agent_graph


# ─── Query Function ───────────────────────────────────────────────────────────

def run_agent(
    query: str,
    thread_id: str = "default",
    chat_history: List[Tuple[str, str]] = None,
) -> str:
    """
    Run the ReAct agent with a user query.

    Args:
        query: User's question or task
        thread_id: Conversation thread ID for memory persistence
        chat_history: Optional previous conversation history

    Returns:
        Agent's final response as string
    """
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}

    # Build initial messages
    messages = []
    if chat_history:
        for human_msg, ai_msg in chat_history:
            messages.append(HumanMessage(content=human_msg))
            messages.append(AIMessage(content=ai_msg))
    messages.append(HumanMessage(content=query))

    # Run agent
    result = agent.invoke(
        {"messages": messages},
        config=config,
    )

    # Extract final AI response
    final_messages = result.get("messages", [])
    for msg in reversed(final_messages):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content

    return "I was unable to generate a response. Please try again."


def stream_agent(
    query: str,
    thread_id: str = "default",
):
    """
    Stream the ReAct agent response.
    Yields intermediate steps and final response.
    """
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}

    messages = [HumanMessage(content=query)]

    for chunk in agent.stream(
        {"messages": messages},
        config=config,
        stream_mode="values",
    ):
        last_message = chunk["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.content:
            yield last_message.content
