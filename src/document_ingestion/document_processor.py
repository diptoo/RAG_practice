"""Document processing module for loading and splitting documents"""

from typing import List, Union
from pathlib import Path
import os

try:
    import pytesseract
    from pdf2image import convert_from_path
    
    # Add local poppler to PATH
    # Assuming this file is in src/document_ingestion/
    # Project root is ../../
    project_root = Path(__file__).parent.parent.parent
    poppler_path = project_root / "poppler" / "poppler-24.08.0" / "Library" / "bin"
    if poppler_path.exists():
        os.environ["PATH"] += os.pathsep + str(poppler_path)

    # Add Tesseract to PATH and set tesseract_cmd
    tesseract_path = Path(r"C:\Program Files\Tesseract-OCR")
    if tesseract_path.exists():
        os.environ["PATH"] += os.pathsep + str(tesseract_path)
        pytesseract.pytesseract.tesseract_cmd = str(tesseract_path / "tesseract.exe")
        
    # Set TESSDATA_PREFIX to use project's tessdata
    tessdata_path = project_root / "tessdata"
    if tessdata_path.exists():
        os.environ["TESSDATA_PREFIX"] = str(tessdata_path)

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
        Load document(s) from a PDF file with OCR fallback and subject injection.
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
                return self._apply_subject_injection(docs, file_path)
        except Exception as e:
            print(f"Standard PDF load failed for {file_path}: {e}")

        # Fallback to OCR
        if not HAS_OCR:
            print(f"OCR required for {file_path} but dependencies missing. Returning empty/garbage.")
            # If we have standard docs (even if garbage), return them as fallback
            if 'standard_docs' in locals() and standard_docs:
                 return self._apply_subject_injection(standard_docs, file_path)
            return []

        print(f"Falling back to OCR for {file_path}")
        try:
            # Check if poppler is installed/available. If not, this might fail.
            # We assume user has poppler installed as per requirements for pdf2image
            images = convert_from_path(file_path)
            
            for i, image in enumerate(images):
                # Use 'ben+eng' for mixed language support
                # Assuming tesseract is in PATH or configured
                try:
                    text = pytesseract.image_to_string(image, lang='ben+eng')
                    doc = Document(
                        page_content=text,
                        metadata={"source": file_path, "page": i, "type": "ocr"}
                    )
                    docs.append(doc)
                except Exception as tesseract_err:
                    print(f"Tesseract error on page {i}: {tesseract_err}")
                    raise tesseract_err
            
            return self._apply_subject_injection(docs, file_path)
            
        except Exception as e:
            print(f"OCR failed for {file_path}: {e}")
            # If standard docs existed but were short/garbage, return them as last resort
            # so we at least have something (even if garbage) rather than crashing the vector store
            if 'standard_docs' in locals() and standard_docs:
                 print(f"Returning standard extracted text for {file_path} despite quality issues.")
                 return self._apply_subject_injection(standard_docs, file_path)
            
        return docs
    
    def _apply_subject_injection(self, docs: List[Document], file_path: str) -> List[Document]:
        """
        Apply subject injection to documents if enabled.
        
        Args:
            docs: List of Document objects
            file_path: Source file path for logging
            
        Returns:
            Documents with subject prepended (if enabled and subject found)
        """
        from src.config.config import Config
        
        if not Config.SUBJECT_INJECTION_ENABLED or not docs:
            return docs
        
        try:
            from src.document_ingestion.subject_extractor import extract_and_inject_subject
            
            print(f"Extracting subject from {Path(file_path).name}...")
            return extract_and_inject_subject(docs)
        except Exception as e:
            print(f"Subject injection failed for {file_path}: {e}")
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
    
    def load_documents_from_files(self, file_paths: List[str]) -> List[Document]:
        """
        Load documents from a list of file paths.
        
        Args:
            file_paths: List of paths to PDF or TXT files
            
        Returns:
            List of loaded documents
        """
        docs = []
        for path in file_paths:
            path = Path(path)
            if path.suffix.lower() == ".pdf":
                docs.extend(self.load_from_pdf(path))
            elif path.suffix.lower() == ".txt":
                docs.extend(self.load_from_txt(path))
        return docs
    
    def load_with_tables(
        self, 
        sources: List[str],
        extract_tables: bool = True,
        generate_table_summaries: bool = True,
        llm=None
    ) -> tuple[List[Document], List[Document]]:
        """
        Load documents with specialized table extraction.
        
        Tables are:
        - Kept intact (not chunked)
        - Summarized by LLM for embedding
        - Stored as Markdown in metadata for LLM context
        
        Args:
            sources: List of file paths or URLs
            extract_tables: Whether to extract tables from PDFs
            generate_table_summaries: Generate LLM summaries for tables
            llm: LLM for summary generation (uses Config.get_llm() if None)
            
        Returns:
            Tuple of (text_documents, table_documents)
        """
        from src.config.config import Config
        
        text_docs = []
        table_docs = []
        
        # Check if table parsing is enabled
        if not Config.TABLE_PARSING_ENABLED:
            extract_tables = False
        
        for src in sources:
            path = Path(src)
            
            if path.suffix.lower() == ".pdf" and extract_tables:
                # Extract tables from PDF
                try:
                    from src.document_ingestion.table_parser import TableParser
                    
                    parser = TableParser(llm=llm)
                    tables = parser.extract_tables_from_pdf(
                        str(path),
                        generate_summaries=generate_table_summaries
                    )
                    table_docs.extend(parser.tables_to_documents(tables))
                except Exception as e:
                    print(f"Warning: Table extraction failed for {path}: {e}")
                
                # Also load text content
                text_docs.extend(self.load_from_pdf(path))
                
            elif path.is_dir():
                # Process all PDFs in directory
                for pdf_path in path.glob("*.pdf"):
                    if extract_tables:
                        try:
                            from src.document_ingestion.table_parser import TableParser
                            
                            parser = TableParser(llm=llm)
                            tables = parser.extract_tables_from_pdf(
                                str(pdf_path),
                                generate_summaries=generate_table_summaries
                            )
                            table_docs.extend(parser.tables_to_documents(tables))
                        except Exception as e:
                            print(f"Warning: Table extraction failed for {pdf_path}: {e}")
                    
                    text_docs.extend(self.load_from_pdf(pdf_path))
                
                # Also load txt files
                for txt_path in path.glob("*.txt"):
                    text_docs.extend(self.load_from_txt(txt_path))
            
            elif src.startswith("http"):
                text_docs.extend(self.load_from_url(src))
            
            elif path.suffix.lower() == ".txt":
                text_docs.extend(self.load_from_txt(path))
            
            else:
                text_docs.extend(self.load_documents([src]))
        
        return text_docs, table_docs