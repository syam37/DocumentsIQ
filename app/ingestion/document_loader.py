"""
Document Loader - Supports PDF, DOCX, and TXT files
Uses PyMuPDF (fitz) for PDFs and python-docx for DOCX
"""
import os
import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import List, Optional
from langchain.schema import Document


def load_pdf_with_fitz(file_path: str) -> List[Document]:
    """Load PDF using PyMuPDF - fast and accurate."""
    documents = []
    file_name = Path(file_path).name
    try:
        doc = fitz.open(file_path)
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "file_name": file_name,
                        "page": page_num + 1,
                        "total_pages": len(doc),
                        "file_type": "pdf",
                    }
                ))
        doc.close()
    except Exception as e:
        print(f"[fitz] Error loading {file_path}: {e}. Falling back to pdfplumber.")
        documents = load_pdf_with_pdfplumber(file_path)
    return documents


def load_pdf_with_pdfplumber(file_path: str) -> List[Document]:
    """Load PDF using pdfplumber - better for tables."""
    documents = []
    file_name = Path(file_path).name
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={
                            "source": file_path,
                            "file_name": file_name,
                            "page": page_num + 1,
                            "total_pages": len(pdf.pages),
                            "file_type": "pdf",
                        }
                    ))
    except Exception as e:
        print(f"[pdfplumber] Error loading {file_path}: {e}")
    return documents


def load_docx(file_path: str) -> List[Document]:
    """Load DOCX file using python-docx."""
    from docx import Document as DocxDocument
    documents = []
    file_name = Path(file_path).name
    try:
        doc = DocxDocument(file_path)
        full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        if full_text.strip():
            documents.append(Document(
                page_content=full_text,
                metadata={
                    "source": file_path,
                    "file_name": file_name,
                    "page": 1,
                    "total_pages": 1,
                    "file_type": "docx",
                }
            ))
    except Exception as e:
        print(f"[docx] Error loading {file_path}: {e}")
    return documents


def load_txt(file_path: str) -> List[Document]:
    """Load plain text file."""
    file_name = Path(file_path).name
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if text.strip():
            return [Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "file_name": file_name,
                    "page": 1,
                    "total_pages": 1,
                    "file_type": "txt",
                }
            )]
    except Exception as e:
        print(f"[txt] Error loading {file_path}: {e}")
    return []


def load_document(file_path: str) -> List[Document]:
    """
    Load a document from file path.
    Supports: .pdf, .docx, .txt
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf_with_fitz(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    else:
        print(f"Unsupported file type: {ext}")
        return []


def load_documents_from_dir(directory: str) -> List[Document]:
    """Load all supported documents from a directory."""
    documents = []
    supported_exts = {".pdf", ".docx", ".txt"}
    dir_path = Path(directory)
    if not dir_path.exists():
        print(f"Directory not found: {directory}")
        return []
    for file_path in dir_path.rglob("*"):
        if file_path.suffix.lower() in supported_exts:
            print(f"Loading: {file_path.name}")
            docs = load_document(str(file_path))
            documents.extend(docs)
    print(f"Loaded {len(documents)} document pages from {directory}")
    return documents


def load_uploaded_files(file_paths: List[str]) -> List[Document]:
    """Load documents from a list of uploaded file paths (Gradio uploads)."""
    documents = []
    for file_path in file_paths:
        if file_path:
            docs = load_document(file_path)
            documents.extend(docs)
            print(f"Loaded {len(docs)} pages from {Path(file_path).name}")
    return documents
