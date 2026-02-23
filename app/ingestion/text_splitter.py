"""
Text Splitter - Chunks documents for embedding
Uses RecursiveCharacterTextSplitter with contract-aware separators
"""
from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.config import CHUNK_SIZE, CHUNK_OVERLAP


# Contract/legal document aware separators
CONTRACT_SEPARATORS = [
    "\n\n\n",       # Section breaks
    "\n\n",         # Paragraph breaks
    "\nARTICLE ",   # Article headers
    "\nSECTION ",   # Section headers
    "\nClause ",    # Clause headers
    "\n1. ",        # Numbered lists
    "\n• ",         # Bullet points
    "\n",           # Line breaks
    ". ",           # Sentences
    " ",            # Words
    "",             # Characters
]


def get_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    use_contract_separators: bool = True,
) -> RecursiveCharacterTextSplitter:
    """Create a text splitter configured for contract documents."""
    separators = CONTRACT_SEPARATORS if use_contract_separators else None
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
        is_separator_regex=False,
    )


def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split a list of documents into chunks.
    Preserves metadata from original documents.
    """
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)

    # Enrich metadata with chunk index
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


def split_text(
    text: str,
    metadata: dict = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split raw text into document chunks.
    Useful for splitting text extracted from a single file.
    """
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.create_documents(
        texts=[text],
        metadatas=[metadata or {}]
    )
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_size"] = len(chunk.page_content)
    return chunks
