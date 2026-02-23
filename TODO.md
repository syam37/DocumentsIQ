# DocumentsIQ - Build TODO

## Phase 1: Project Setup ✅
- [x] Create project folder structure
- [x] Create .gitignore
- [x] Create .env with API keys
- [x] Create .env.example
- [x] Create requirements.txt
- [x] Create app/config.py
- [x] Create all __init__.py files
- [x] Initialize Git repo
- [x] Push to GitHub (branches: master, dev, prod, exp)

## Phase 2: Ingestion Pipeline ✅
- [x] app/ingestion/document_loader.py
- [x] app/ingestion/text_splitter.py
- [x] app/ingestion/embeddings.py (Google text-embedding-004)

## Phase 3: Vector Store ✅
- [x] app/vectorstore/chroma_store.py (ChromaDB persistent store)

## Phase 4: RAG Chain ✅
- [x] app/chains/rag_chain.py (history-aware conversational RAG)
  - [x] get_llm() - Gemini 1.5 Pro
  - [x] build_rag_chain() - history-aware retriever
  - [x] query_documents() - main query function
  - [x] extract_key_segments() - key clause extraction

## Phase 5: Comparison Chain ✅
- [x] app/chains/comparison_chain.py
  - [x] compare_documents() - doc vs doc
  - [x] check_against_foundation_rules() - compliance check via ChromaDB
  - [x] check_document_against_rules_direct() - direct rules text

## Phase 6: Competitor Chain ✅
- [x] app/chains/competitor_chain.py
  - [x] analyze_competitor() - single competitor
  - [x] analyze_multiple_competitors() - multi-competitor
  - [x] analyze_competitors_from_vectorstore() - from ChromaDB
  - [x] extract_competitor_insights() - focused extraction

## Phase 7: LangGraph ReAct Agent ✅
- [x] app/agents/tools.py
  - [x] document_search tool
  - [x] extract_key_segments tool
  - [x] compare_two_documents tool
  - [x] check_compliance tool
  - [x] google_search tool
  - [x] analyze_competitors tool
  - [x] search_knowledge_base tool
- [x] app/agents/react_agent.py
  - [x] AgentState (TypedDict)
  - [x] LangGraph StateGraph with MemorySaver
  - [x] run_agent() function
  - [x] stream_agent() function

## Phase 8: Knowledge Base ✅
- [x] app/knowledge_base/kb_manager.py
  - [x] ingest_master_content()
  - [x] save_response_to_kb()
  - [x] search_kb()
  - [x] generate_with_kb_context()

## Phase 9: Utilities ✅
- [x] app/utils/google_search.py (Serper API)
- [x] app/utils/observability.py (Langfuse tracing)

## Phase 10: Gradio UI ✅
- [x] app/main.py
  - [x] Tab 1: Upload Documents (contracts, rules, competitors, KB)
  - [x] Tab 2: Document Q&A (conversational RAG)
  - [x] Tab 3: Extract Key Segments
  - [x] Tab 4: Compare Documents
  - [x] Tab 5: Policy / Rules Check
  - [x] Tab 6: Competitor Analysis
  - [x] Tab 7: AI Agent (LangGraph ReAct)

## Phase 11: Environment & Dependencies ⏳
- [x] Create Python venv
- [ ] Install all requirements (in progress...)
- [ ] Verify imports work

## Phase 12: Testing ⏳
- [ ] Test document ingestion (PDF, DOCX, TXT)
- [ ] Test RAG Q&A
- [ ] Test document comparison
- [ ] Test compliance check
- [ ] Test competitor analysis
- [ ] Test AI agent
- [ ] Test Google search
- [ ] Launch Gradio UI and verify all tabs

## Phase 13: GitHub CI/CD ⏳
- [ ] Commit all code to exp branch
- [ ] Push to GitHub
- [ ] Merge exp → dev
- [ ] Merge dev → prod
