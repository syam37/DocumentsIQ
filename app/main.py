"""
DocumentsIQ - Main Gradio UI
Contract Intelligence Tool powered by Google Gemini + LangGraph
"""
import os
import sys
import gradio as gr
from pathlib import Path
from typing import List, Tuple, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import APP_TITLE, validate_config
from app.ingestion.document_loader import load_uploaded_files
from app.ingestion.text_splitter import split_documents
from app.config import (
    COLLECTION_CONTRACTS,
    COLLECTION_COMPETITORS,
    COLLECTION_FOUNDATION_RULES,
    COLLECTION_MASTER_CONTENT,
)
from app.vectorstore.chroma_store import (
    add_documents_to_store,
    get_collection_count,
    list_collections,
)
from app.chains.rag_chain import query_documents, extract_key_segments
from app.chains.comparison_chain import (
    compare_documents,
    check_against_foundation_rules,
    check_document_against_rules_direct,
)
from app.chains.competitor_chain import analyze_competitor
from app.agents.react_agent import run_agent
from app.knowledge_base.kb_manager import (
    ingest_master_content,
    save_response_to_kb,
    get_kb_status,
)
from app.utils.observability import trace_query

# ─── State ────────────────────────────────────────────────────────────────────

# In-memory storage for uploaded document content (for direct comparison)
_uploaded_docs: dict = {}


# ─── Helper Functions ─────────────────────────────────────────────────────────

def _get_doc_text(file_path: str) -> str:
    """Extract full text from a document file."""
    docs = load_uploaded_files([file_path])
    return "\n\n".join([d.page_content for d in docs])


def _ingest_to_collection(file_paths: List[str], collection_name: str) -> str:
    """Ingest files into a ChromaDB collection."""
    if not file_paths:
        return "No files provided."
    docs = load_uploaded_files(file_paths)
    if not docs:
        return "Could not load any documents. Please check file format."
    chunks = split_documents(docs)
    add_documents_to_store(chunks, collection_name)
    file_names = [Path(fp).name for fp in file_paths if fp]
    return f"Successfully ingested {len(file_names)} file(s) → {len(chunks)} chunks into '{collection_name}'.\nFiles: {', '.join(file_names)}"


# ─── Tab 1: Upload & Ingest ───────────────────────────────────────────────────

def upload_contracts(files) -> str:
    if not files:
        return "Please upload at least one file."
    file_paths = [f.name for f in files] if hasattr(files[0], 'name') else files
    return _ingest_to_collection(file_paths, COLLECTION_CONTRACTS)


def upload_foundation_rules(files) -> str:
    if not files:
        return "Please upload at least one file."
    file_paths = [f.name for f in files] if hasattr(files[0], 'name') else files
    return _ingest_to_collection(file_paths, COLLECTION_FOUNDATION_RULES)


def upload_competitors(files) -> str:
    if not files:
        return "Please upload at least one file."
    file_paths = [f.name for f in files] if hasattr(files[0], 'name') else files
    return _ingest_to_collection(file_paths, COLLECTION_COMPETITORS)


def upload_master_content(files) -> str:
    if not files:
        return "Please upload at least one file."
    file_paths = [f.name for f in files] if hasattr(files[0], 'name') else files
    result = ingest_master_content(file_paths)
    return result.get("message", "Ingestion complete.")


def get_system_status() -> str:
    """Get current system status."""
    try:
        collections = {
            "Contracts": get_collection_count(COLLECTION_CONTRACTS),
            "Foundation Rules": get_collection_count(COLLECTION_FOUNDATION_RULES),
            "Competitors": get_collection_count(COLLECTION_COMPETITORS),
            "Master Content / KB": get_collection_count(COLLECTION_MASTER_CONTENT),
        }
        status_lines = ["**DocumentsIQ System Status**\n"]
        for name, count in collections.items():
            icon = "✅" if count > 0 else "⚪"
            status_lines.append(f"{icon} {name}: {count} chunks indexed")
        return "\n".join(status_lines)
    except Exception as e:
        return f"Error getting status: {e}"


# ─── Tab 2: Document Q&A (RAG) ────────────────────────────────────────────────

def chat_with_documents(
    message: str,
    history: List[Tuple[str, str]],
    collection_choice: str,
) -> Tuple[str, List[Tuple[str, str]]]:
    """Conversational RAG over uploaded documents."""
    if not message.strip():
        return "", history

    collection_map = {
        "Contracts": COLLECTION_CONTRACTS,
        "Foundation Rules": COLLECTION_FOUNDATION_RULES,
        "Competitors": COLLECTION_COMPETITORS,
        "Knowledge Base": COLLECTION_MASTER_CONTENT,
    }
    collection = collection_map.get(collection_choice, COLLECTION_CONTRACTS)

    try:
        result = query_documents(
            question=message,
            collection_name=collection,
            chat_history=history,
        )
        answer = result["answer"]

        # Add source references
        source_docs = result.get("source_documents", [])
        if source_docs:
            sources = set()
            for doc in source_docs:
                fname = doc.metadata.get("file_name", "Unknown")
                page = doc.metadata.get("page", "?")
                sources.add(f"{fname} (p.{page})")
            answer += f"\n\n*Sources: {', '.join(sources)}*"

        trace_query(message, answer, "rag_query")
        history.append((message, answer))
        return "", history
    except Exception as e:
        error_msg = f"Error: {str(e)}\n\nPlease make sure documents are uploaded first."
        history.append((message, error_msg))
        return "", history


# ─── Tab 3: Extract Key Segments ─────────────────────────────────────────────

def extract_segments_from_upload(file) -> str:
    """Extract key segments from an uploaded document."""
    if not file:
        return "Please upload a document."
    try:
        file_path = file.name if hasattr(file, 'name') else file
        doc_text = _get_doc_text(file_path)
        if not doc_text.strip():
            return "Could not extract text from the document."
        result = extract_key_segments(doc_text)
        trace_query(Path(file_path).name, result, "extract_segments")
        return result
    except Exception as e:
        return f"Error extracting segments: {str(e)}"


# ─── Tab 4: Compare Documents ─────────────────────────────────────────────────

def compare_uploaded_documents(
    file_a,
    file_b,
    focus_query: str,
) -> str:
    """Compare two uploaded documents."""
    if not file_a or not file_b:
        return "Please upload both documents to compare."
    try:
        path_a = file_a.name if hasattr(file_a, 'name') else file_a
        path_b = file_b.name if hasattr(file_b, 'name') else file_b

        text_a = _get_doc_text(path_a)
        text_b = _get_doc_text(path_b)

        if not text_a or not text_b:
            return "Could not extract text from one or both documents."

        result = compare_documents(
            doc_a_content=text_a,
            doc_b_content=text_b,
            doc_a_name=Path(path_a).name,
            doc_b_name=Path(path_b).name,
            user_query=focus_query,
        )
        trace_query(f"Compare: {Path(path_a).name} vs {Path(path_b).name}", result, "compare")
        return result
    except Exception as e:
        return f"Error comparing documents: {str(e)}"


# ─── Tab 5: Policy / Rules Check ─────────────────────────────────────────────

def check_policy_compliance(
    contract_file,
    rules_file,
    concern: str,
) -> str:
    """Check a contract against foundation rules."""
    if not contract_file:
        return "Please upload a contract document."
    try:
        contract_path = contract_file.name if hasattr(contract_file, 'name') else contract_file
        contract_text = _get_doc_text(contract_path)

        if rules_file:
            rules_path = rules_file.name if hasattr(rules_file, 'name') else rules_file
            rules_text = _get_doc_text(rules_path)
            result = check_document_against_rules_direct(contract_text, rules_text, concern)
        else:
            # Use rules from ChromaDB
            result = check_against_foundation_rules(contract_text, concern)

        trace_query(f"Compliance check: {Path(contract_path).name}", result, "compliance_check")
        return result
    except Exception as e:
        return f"Error checking compliance: {str(e)}"


# ─── Tab 6: Competitor Analysis ───────────────────────────────────────────────

def run_competitor_analysis(
    our_file,
    competitor_file,
    analysis_focus: str,
) -> str:
    """Analyze competitor document vs our document."""
    if not our_file or not competitor_file:
        return "Please upload both your document and the competitor's document."
    try:
        our_path = our_file.name if hasattr(our_file, 'name') else our_file
        comp_path = competitor_file.name if hasattr(competitor_file, 'name') else competitor_file

        our_text = _get_doc_text(our_path)
        comp_text = _get_doc_text(comp_path)

        result = analyze_competitor(
            our_content=our_text,
            competitor_content=comp_text,
            user_query=analysis_focus,
            our_name=Path(our_path).name,
            competitor_name=Path(comp_path).name,
        )
        trace_query(f"Competitor analysis vs {Path(comp_path).name}", result, "competitor_analysis")
        return result
    except Exception as e:
        return f"Error analyzing competitor: {str(e)}"


# ─── Tab 7: AI Agent ──────────────────────────────────────────────────────────

def run_agentic_query(
    message: str,
    agent_history: List[Tuple[str, str]],
    thread_id: str,
) -> Tuple[str, List[Tuple[str, str]]]:
    """Run the LangGraph ReAct agent."""
    if not message.strip():
        return "", agent_history
    try:
        response = run_agent(
            query=message,
            thread_id=thread_id or "default",
            chat_history=agent_history,
        )
        trace_query(message, response, "agent_query")
        agent_history.append((message, response))
        return "", agent_history
    except Exception as e:
        error_msg = f"Agent error: {str(e)}"
        agent_history.append((message, error_msg))
        return "", agent_history


# ─── Gradio UI ────────────────────────────────────────────────────────────────

def build_ui():
    """Build the Gradio UI."""

    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
        ),
        css="""
        .header-text { text-align: center; margin-bottom: 10px; }
        .status-box { background: #f0f4f8; border-radius: 8px; padding: 10px; }
        footer { display: none !important; }
        """,
    ) as demo:

        # ── Header ──
        gr.Markdown(
            f"""
            <div class="header-text">
            <h1>📄 DocumentsIQ</h1>
            <p><em>Contract Intelligence Tool powered by Google Gemini + LangGraph</em></p>
            </div>
            """,
        )

        # ── Tab Layout ──
        with gr.Tabs():

            # ── Tab 1: Upload Documents ──
            with gr.Tab("📁 Upload Documents"):
                gr.Markdown("### Upload documents to index them for analysis")

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 📋 Contracts")
                        contract_upload = gr.File(
                            label="Upload Contracts (PDF, DOCX, TXT)",
                            file_count="multiple",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        contract_btn = gr.Button("Ingest Contracts", variant="primary")
                        contract_status = gr.Textbox(label="Status", interactive=False)

                    with gr.Column():
                        gr.Markdown("#### 📜 Foundation Rules / Policies")
                        rules_upload = gr.File(
                            label="Upload Foundation Rules (PDF, DOCX, TXT)",
                            file_count="multiple",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        rules_btn = gr.Button("Ingest Foundation Rules", variant="primary")
                        rules_status = gr.Textbox(label="Status", interactive=False)

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 🏢 Competitor Documents")
                        competitor_upload = gr.File(
                            label="Upload Competitor Docs (PDF, DOCX, TXT)",
                            file_count="multiple",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        competitor_btn = gr.Button("Ingest Competitor Docs", variant="primary")
                        competitor_status = gr.Textbox(label="Status", interactive=False)

                    with gr.Column():
                        gr.Markdown("#### 🧠 Master Content / Knowledge Base")
                        kb_upload = gr.File(
                            label="Upload Master Content (PDF, DOCX, TXT)",
                            file_count="multiple",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        kb_btn = gr.Button("Ingest to Knowledge Base", variant="primary")
                        kb_status = gr.Textbox(label="Status", interactive=False)

                gr.Markdown("---")
                with gr.Row():
                    status_btn = gr.Button("🔄 Refresh System Status", variant="secondary")
                    system_status = gr.Markdown(value=get_system_status())

                # Events
                contract_btn.click(upload_contracts, inputs=[contract_upload], outputs=[contract_status])
                rules_btn.click(upload_foundation_rules, inputs=[rules_upload], outputs=[rules_status])
                competitor_btn.click(upload_competitors, inputs=[competitor_upload], outputs=[competitor_status])
                kb_btn.click(upload_master_content, inputs=[kb_upload], outputs=[kb_status])
                status_btn.click(get_system_status, outputs=[system_status])

            # ── Tab 2: Document Q&A ──
            with gr.Tab("💬 Document Q&A"):
                gr.Markdown("### Ask questions about your uploaded documents")

                collection_choice = gr.Radio(
                    choices=["Contracts", "Foundation Rules", "Competitors", "Knowledge Base"],
                    value="Contracts",
                    label="Search in:",
                    interactive=True,
                )
                chatbot = gr.Chatbot(
                    label="Document Q&A",
                    height=450,
                    show_copy_button=True,
                )
                with gr.Row():
                    chat_input = gr.Textbox(
                        placeholder="Ask anything about your documents...",
                        label="Your Question",
                        scale=4,
                    )
                    chat_submit = gr.Button("Send", variant="primary", scale=1)
                clear_chat = gr.Button("Clear Chat", variant="secondary")

                chat_submit.click(
                    chat_with_documents,
                    inputs=[chat_input, chatbot, collection_choice],
                    outputs=[chat_input, chatbot],
                )
                chat_input.submit(
                    chat_with_documents,
                    inputs=[chat_input, chatbot, collection_choice],
                    outputs=[chat_input, chatbot],
                )
                clear_chat.click(lambda: ([], ""), outputs=[chatbot, chat_input])

            # ── Tab 3: Extract Key Segments ──
            with gr.Tab("🔍 Extract Key Segments"):
                gr.Markdown("### Extract key clauses, parties, dates, and obligations from a document")

                extract_file = gr.File(
                    label="Upload Document to Extract",
                    file_types=[".pdf", ".docx", ".txt"],
                )
                extract_btn = gr.Button("Extract Key Segments", variant="primary", size="lg")
                extract_output = gr.Markdown(label="Extracted Segments")

                extract_btn.click(
                    extract_segments_from_upload,
                    inputs=[extract_file],
                    outputs=[extract_output],
                )

            # ── Tab 4: Compare Documents ──
            with gr.Tab("⚖️ Compare Documents"):
                gr.Markdown("### Compare two documents side-by-side")

                with gr.Row():
                    doc_a_upload = gr.File(
                        label="Document A",
                        file_types=[".pdf", ".docx", ".txt"],
                    )
                    doc_b_upload = gr.File(
                        label="Document B",
                        file_types=[".pdf", ".docx", ".txt"],
                    )

                compare_focus = gr.Textbox(
                    label="Focus Area (optional)",
                    placeholder="e.g., payment terms, termination clauses, liability...",
                )
                compare_btn = gr.Button("Compare Documents", variant="primary", size="lg")
                compare_output = gr.Markdown(label="Comparison Analysis")

                compare_btn.click(
                    compare_uploaded_documents,
                    inputs=[doc_a_upload, doc_b_upload, compare_focus],
                    outputs=[compare_output],
                )

            # ── Tab 5: Policy Check ──
            with gr.Tab("✅ Policy / Rules Check"):
                gr.Markdown("### Check document compliance against foundation rules")

                with gr.Row():
                    policy_contract = gr.File(
                        label="Contract to Check",
                        file_types=[".pdf", ".docx", ".txt"],
                    )
                    policy_rules = gr.File(
                        label="Foundation Rules (optional - uses indexed rules if not provided)",
                        file_types=[".pdf", ".docx", ".txt"],
                    )

                policy_concern = gr.Textbox(
                    label="Specific Concern (optional)",
                    placeholder="e.g., data privacy compliance, payment terms, IP ownership...",
                )
                policy_btn = gr.Button("Check Compliance", variant="primary", size="lg")
                policy_output = gr.Markdown(label="Compliance Analysis")

                policy_btn.click(
                    check_policy_compliance,
                    inputs=[policy_contract, policy_rules, policy_concern],
                    outputs=[policy_output],
                )

            # ── Tab 6: Competitor Analysis ──
            with gr.Tab("🏆 Competitor Analysis"):
                gr.Markdown("### Analyze competitor documents vs your company's documents")

                with gr.Row():
                    our_doc = gr.File(
                        label="Our Document",
                        file_types=[".pdf", ".docx", ".txt"],
                    )
                    comp_doc = gr.File(
                        label="Competitor Document",
                        file_types=[".pdf", ".docx", ".txt"],
                    )

                comp_focus = gr.Textbox(
                    label="Analysis Focus (optional)",
                    placeholder="e.g., pricing terms, SLA, liability, IP rights...",
                )
                comp_btn = gr.Button("Analyze Competitor", variant="primary", size="lg")
                comp_output = gr.Markdown(label="Competitive Analysis")

                comp_btn.click(
                    run_competitor_analysis,
                    inputs=[our_doc, comp_doc, comp_focus],
                    outputs=[comp_output],
                )

            # ── Tab 7: AI Agent ──
            with gr.Tab("🤖 AI Agent"):
                gr.Markdown(
                    """### LangGraph ReAct Agent
                    The AI agent can autonomously search documents, compare, check compliance,
                    search the web, and analyze competitors to answer complex queries."""
                )

                thread_id_input = gr.Textbox(
                    label="Session ID (for conversation memory)",
                    value="session_1",
                    placeholder="Enter a session ID...",
                )
                agent_chatbot = gr.Chatbot(
                    label="AI Agent",
                    height=450,
                    show_copy_button=True,
                )
                with gr.Row():
                    agent_input = gr.Textbox(
                        placeholder="Ask the AI agent anything about your documents...",
                        label="Your Query",
                        scale=4,
                    )
                    agent_submit = gr.Button("Ask Agent", variant="primary", scale=1)
                clear_agent = gr.Button("Clear Agent Chat", variant="secondary")

                agent_submit.click(
                    run_agentic_query,
                    inputs=[agent_input, agent_chatbot, thread_id_input],
                    outputs=[agent_input, agent_chatbot],
                )
                agent_input.submit(
                    run_agentic_query,
                    inputs=[agent_input, agent_chatbot, thread_id_input],
                    outputs=[agent_input, agent_chatbot],
                )
                clear_agent.click(lambda: ([], ""), outputs=[agent_chatbot, agent_input])

    return demo


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  {APP_TITLE}")
    print(f"{'='*60}\n")

    # Validate config
    try:
        validate_config()
        print("Configuration validated successfully.")
    except ValueError as e:
        print(f"Configuration error: {e}")
        sys.exit(1)

    # Build and launch UI
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )
