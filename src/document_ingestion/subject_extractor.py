"""Subject Extractor module for extracting product/subject names from documents.

This module uses an LLM to extract the main subject or product name from the first
page of a document, then injects it into all chunks for better retrieval.
"""

from typing import List, Optional
from langchain_core.documents import Document


# LLM prompt for subject extraction
SUBJECT_EXTRACTION_PROMPT = """You are analyzing a banking circular or policy document.

Extract the main SUBJECT or PRODUCT NAME from this text. This is typically found in:
- The subject line (e.g., "Subject: Introduction of Smart Account")
- The title or header
- The first paragraph describing what the document is about

Rules:
1. Extract ONLY the product name or subject, not the full sentence
2. If available, provide BOTH English and Bangla names in format: "English Name (বাংলা নাম)"
3. Keep it concise - typically 2-5 words per language
4. If no clear product/subject is found, return "NONE"

Examples:
- Input: "Circular 1244/24... regarding introduction of Janata Smart Account..."
  Output: Janata Bank Smart Account (জনতা ব্যাংক স্মার্ট একাউন্ট)

- Input: "বিষয়: স্মার্ট একাউন্ট চালুকরণ প্রসঙ্গে..."
  Output: Smart Account (স্মার্ট একাউন্ট)

- Input: "BRPD Circular regarding loan classification..."
  Output: Loan Classification

---
TEXT TO ANALYZE:
{text}
---

Extracted Subject (or NONE if not found):"""


def extract_subject_from_text(
    first_page_text: str,
    llm=None,
    max_chars: int = 2000
) -> Optional[str]:
    """
    Extract the main subject/product name from document text using LLM.
    
    Args:
        first_page_text: Text from the first page of the document
        llm: LangChain LLM instance (uses Config.get_llm() if None)
        max_chars: Maximum characters to send to LLM (default 2000)
        
    Returns:
        Extracted subject string, or None if not found
    """
    if not first_page_text or not first_page_text.strip():
        return None
    
    # Truncate text if too long
    text_to_analyze = first_page_text[:max_chars]
    
    # Get LLM if not provided
    if llm is None:
        from src.config.config import Config
        llm = Config.get_llm()
    
    try:
        # Format prompt
        prompt = SUBJECT_EXTRACTION_PROMPT.format(text=text_to_analyze)
        
        # Call LLM
        response = llm.invoke(prompt)
        
        # Extract content from response
        if hasattr(response, 'content'):
            subject = response.content.strip()
        else:
            subject = str(response).strip()
        
        # Check if valid subject was found
        if subject.upper() == "NONE" or not subject:
            print(f"  No subject found in document")
            return None
        
        print(f"  Extracted subject: {subject}")
        return subject
        
    except Exception as e:
        print(f"  Subject extraction failed: {e}")
        return None


def inject_subject_to_documents(
    documents: List[Document],
    subject: str,
    prefix_format: str = "Subject: {subject}. "
) -> List[Document]:
    """
    Prepend the subject to every document's page_content.
    
    Args:
        documents: List of Document objects to modify
        subject: The subject string to prepend
        prefix_format: Format string for the prefix (default: "Subject: {subject}. ")
        
    Returns:
        List of modified Document objects with subject prepended
    """
    if not subject or not documents:
        return documents
    
    prefix = prefix_format.format(subject=subject)
    
    modified_docs = []
    for doc in documents:
        # Create new document with subject prefix
        new_content = prefix + doc.page_content
        
        # Copy metadata and add subject info
        new_metadata = {**doc.metadata, "extracted_subject": subject}
        
        modified_docs.append(Document(
            page_content=new_content,
            metadata=new_metadata
        ))
    
    return modified_docs


def extract_and_inject_subject(
    documents: List[Document],
    llm=None
) -> List[Document]:
    """
    Convenience function: Extract subject from first document and inject into all.
    
    Args:
        documents: List of Document objects (first one used for extraction)
        llm: LangChain LLM instance (optional)
        
    Returns:
        List of documents with subject prepended to all
    """
    if not documents:
        return documents
    
    # Extract subject from first page
    first_page_text = documents[0].page_content
    subject = extract_subject_from_text(first_page_text, llm)
    
    if subject:
        return inject_subject_to_documents(documents, subject)
    
    return documents
