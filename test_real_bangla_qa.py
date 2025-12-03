
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.config.config import Config

def test_real_bangla_qa():
    print("--- Starting Real Bangla RAG Test ---")
    
    # 1. Setup
    pdf_file = Path("data/nov242025dfiml22.pdf")
    if not pdf_file.exists():
        print(f"Error: {pdf_file} not found!")
        return

    # 2. Ingestion
    print(f"Loading {pdf_file.name}...")
    processor = DocumentProcessor()
    docs = processor.load_from_pdf(pdf_file)
    chunks = processor.split_documents(docs)
    print(f"Loaded {len(chunks)} chunks.")
    
    # 3. Vector Store
    print("Creating vector store...")
    vector_store = VectorStore(use_local=True) 
    vector_store.create_vectorstore(chunks)
    
    # 4. Retrieval & QA
    # Based on the snippet "DFIM Circular No. 22" and "Date: 24 November 2025" (in Bangla)
    # Query: "সার্কুলার নম্বর কত?" (What is the circular number?)
    # Query: "তারিখ কত?" (What is the date?)
    
    queries = [
        "সার্কুলার নম্বর কত?",
        "এই সার্কুলারের বিষয় কী?"
    ]
    
    print("\n--- Testing Queries ---")
    for query in queries:
        print(f"\nQuery: {query}")
        
        # Test Retrieval
        retrieved_docs = vector_store.retrieve(query)
        print(f"Retrieved {len(retrieved_docs)} docs.")
        if retrieved_docs:
            print(f"Top Result Snippet: {retrieved_docs[0].page_content[:300]}...")
        else:
            print("No results found.")

if __name__ == "__main__":
    test_real_bangla_qa()
