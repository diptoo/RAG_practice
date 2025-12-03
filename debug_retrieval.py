
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.config.config import Config

def debug_retrieval():
    # Force UTF-8 for stdout
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
        
    print("--- Debugging Retrieval ---")
    
    # 1. Load Documents
    print("Loading documents from 'data' folder...")
    processor = DocumentProcessor()
    # Force reload from data directory
    docs = processor.load_from_pdf_dir("data")
    chunks = processor.split_documents(docs)
    print(f"Total Chunks: {len(chunks)}")
    
    # 2. Vector Store
    print("Creating vector store...")
    # Using local to match likely user scenario or what's failing
    vector_store = VectorStore(use_local=True) 
    vector_store.create_vectorstore(chunks)
    
    # 3. Test Queries
    queries = [
        "basic bank related bb circular",
        "বাংলাদেশ ব্যাংকের সার্কুলারে বিদেশ ভ্রমণ সম্পর্কে কি বলা হয়েছে?"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        results = vector_store.retrieve(query, k=5) # Increase k to see if it's just low ranking
        
        if not results:
            print("No results found.")
        else:
            for i, doc in enumerate(results):
                print(f"Rank {i+1}: {doc.page_content[:200]}...")
                print(f"Source: {doc.metadata.get('source', 'Unknown')}")
                print("-" * 20)

if __name__ == "__main__":
    debug_retrieval()
