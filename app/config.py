"""
Configuration module for DocumentsIQ
Loads all settings from .env file
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
CHROMA_PERSIST_DIR = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "vectordb")

# ─── API Keys ─────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# ─── LLM Settings ─────────────────────────────────────────────────────────────
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "8192"))

# ─── App Settings ─────────────────────────────────────────────────────────────
APP_TITLE = os.getenv("APP_TITLE", "DocumentsIQ - Contract Intelligence Tool")
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ─── Data Subdirectories ──────────────────────────────────────────────────────
CONTRACTS_DIR = DATA_DIR / "contracts"
MASTER_CONTENT_DIR = DATA_DIR / "master_content"
COMPETITORS_DIR = DATA_DIR / "competitors"
FOUNDATION_RULES_DIR = DATA_DIR / "foundation_rules"

# ─── ChromaDB Collection Names ────────────────────────────────────────────────
COLLECTION_CONTRACTS = "contracts"
COLLECTION_MASTER_CONTENT = "master_content"
COLLECTION_COMPETITORS = "competitors"
COLLECTION_FOUNDATION_RULES = "foundation_rules"

# ─── Ensure directories exist ─────────────────────────────────────────────────
for directory in [
    DATA_DIR,
    CONTRACTS_DIR,
    MASTER_CONTENT_DIR,
    COMPETITORS_DIR,
    FOUNDATION_RULES_DIR,
    CHROMA_PERSIST_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# ─── Validation ───────────────────────────────────────────────────────────────
def validate_config():
    """Validate that required API keys are set."""
    errors = []
    if not GOOGLE_API_KEY:
        errors.append("GOOGLE_API_KEY is not set in .env file")
    if errors:
        raise ValueError("\n".join(errors))
    return True
