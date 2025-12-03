"""Document processing module for loading and splitting documents"""

from typing import List, Union
from pathlib import Path
import os
try:
    import pytesseract
    from pdf2image import convert_from_path
    HAS_OCR = True
except ImportError:
    HAS_OCR = False
    print("Warning: pytesseract or pdf2image not found. OCR will be disabled.")

from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    PyPDFDirectoryLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentProcessor:
    """Handles document loading and splitting"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "।", "\n", " ", ""] # Added Bangla full stop '।'
        )

    def load_from_pdf_dir(self, directory: Union[str, Path]) -> List[Document]:
        """Load documents from all PDFs inside a directory"""
        # We want to use our custom logic for each PDF, so we iterate manually
        directory = Path(directory)
        docs = []
        for file_path in directory.glob("*.pdf"):
            docs.extend(self.load_from_pdf(file_path))
        return docs

    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a TXT file"""
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        return docs

    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load document(s) from a PDF file with OCR fallback
        """
        file_path = str(file_path)
        docs = []
        
        # Try standard PDF loading first
        try:
            loader = PyPDFLoader(file_path)
            standard_docs = loader.load()
            
            # Check if text extraction was successful and meaningful
            total_text_len = sum(len(doc.page_content.strip()) for doc in standard_docs)
            
            # Heuristic to detect "garbage" text (common in Bangla PDFs with ANSI fonts)
            is_garbage = False
            if total_text_len > 100:
                full_text = "".join(doc.page_content for doc in standard_docs)
                
                # 1. Check for Bangla characters
                bangla_chars = sum(1 for c in full_text if '\u0980' <= c <= '\u09ff')
                bangla_ratio = bangla_chars / len(full_text)
                
                # 2. Check for common English words (to distinguish English from ANSI garbage)
                # ANSI Bangla often uses English letters but won't form valid English words
                common_words = {'the', 'and', 'of', 'to', 'in', 'is', 'that', 'for', 'with', 'on', 'at', 'by'}
                words = set(full_text.lower().split())
                found_common_words = words.intersection(common_words)
                
                # Logic: 
                # - If it has Bangla chars, it's likely Unicode Bangla (Good)
                # - If it has common English words, it's likely English (Good)
                # - If it has neither, but has text, it's likely ANSI Garbage (Bad)
                
                if bangla_ratio < 0.05 and len(found_common_words) < 5:
                    print(f"Detected potential garbage text in {file_path}. Falling back to OCR.")
                    is_garbage = True

            if total_text_len > 100 and not is_garbage:
                # Apply cleaning to standard extracted text
                for doc in standard_docs:
                    # Simple cleaning: replace multiple newlines with single newline
                    doc.page_content = doc.page_content.replace('\r\n', '\n').replace('\n\n\n', '\n\n')
                    docs.append(doc)
                return docs
        except Exception as e:
            print(f"Standard PDF load failed for {file_path}: {e}")

        # Fallback to OCR
        if not HAS_OCR:
            print(f"OCR required for {file_path} but dependencies missing. Returning empty/garbage.")
            # If we have standard docs (even if garbage), return them as fallback
            if 'standard_docs' in locals() and standard_docs:
                 return standard_docs
            return []

        print(f"Falling back to OCR for {file_path}")
        try:
            # Check if poppler is installed/available. If not, this might fail.
            # We assume user has poppler installed as per requirements for pdf2image
            images = convert_from_path(file_path)
            
            ocr_text = ""
            for i, image in enumerate(images):
                # Use 'ben+eng' for mixed language support
                # Assuming tesseract is in PATH or configured
                text = pytesseract.image_to_string(image, lang='ben+eng')
                ocr_text += text + "\n\n"
            
            doc = Document(
                page_content=ocr_text,
                metadata={"source": file_path, "type": "ocr"}
            )
            docs.append(doc)
            return docs
            
        except Exception as e:
            print(f"OCR failed for {file_path}: {e}")
            # If standard docs existed but were short/garbage, return them as last resort
            # so we at least have something (even if garbage) rather than crashing the vector store
            if 'standard_docs' in locals() and standard_docs:
                 print(f"Returning standard extracted text for {file_path} despite quality issues.")
                 return standard_docs
            
        return docs
    
    def load_documents(self, sources: List[str]) -> List[Document]:
        """
        Load documents from URLs, PDF directories, or TXT files

        Args:
            sources: List of URLs, PDF folder paths, or TXT file paths

        Returns:
            List of loaded documents
        """
        docs: List[Document] = []
        for src in sources:
            if src.startswith("http://") or src.startswith("https://"):
                docs.extend(self.load_from_url(src))
                continue
           
            path = Path(src)
            if path.is_dir():  # PDF directory
                docs.extend(self.load_from_pdf_dir(path))
            elif path.suffix.lower() == ".txt":
                docs.extend(self.load_from_txt(path))
            elif path.suffix.lower() == ".pdf":
                 docs.extend(self.load_from_pdf(path))
            else:
                # Fallback for "data" string if it was hardcoded in previous usage
                if src == "data" and Path("data").is_dir():
                    docs.extend(self.load_from_pdf_dir("data"))
                else:
                    print(f"Warning: Unsupported source type: {src}")
        return docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of documents to split
            
        Returns:
            List of split documents
        """
        return self.splitter.split_documents(documents)
    
    def process_urls(self, urls: List[str]) -> List[Document]:
        """
        Complete pipeline to load and split documents
        
        Args:
            urls: List of URLs to process
            
        Returns:
            List of processed document chunks
        """
        docs = self.load_documents(urls)
        return self.split_documents(docs)