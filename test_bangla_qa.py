
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder
from src.config.config import Config

def test_bangla_rag():
    print("--- Starting Bangla RAG Test ---")
    
    # 1. Setup
    sample_file = Path("data/sample_bangla.txt")
    if not sample_file.exists():
        print("Error: sample_bangla.txt not found!")
        return

    # 2. Ingestion
    print("Loading documents...")
    processor = DocumentProcessor()
    docs = processor.load_from_txt(sample_file)
    chunks = processor.split_documents(docs)
    print(f"Loaded {len(chunks)} chunks.")
    
    # 3. Vector Store
    print("Creating vector store...")
    # Use local embeddings to be safe/fast, or let it default to OpenAI if key exists
    vector_store = VectorStore(use_local=True) 
    vector_store.create_vectorstore(chunks)
    
    # 4. Retrieval & QA
    queries = [
        "খেলাপি ঋণের হার কত ছিল?",
        "এসএমই ঋণের সুদের হার কেমন?",
        "বাংলাদেশ ব্যাংক কী জারি করেছে?"
    ]
    
    print("\n--- Testing Queries ---")
    for query in queries:
        print(f"\nQuery: {query}")
        
        # Test Retrieval
        retrieved_docs = vector_store.retrieve(query)
        print(f"Retrieved {len(retrieved_docs)} docs.")
        if retrieved_docs:
            print(f"Top Result: {retrieved_docs[0].page_content.strip()}")
        
        # Note: We are not testing the LLM generation here to avoid API costs/dependency 
        # in this script, but retrieval proves the embeddings work.
        # If we want to test full generation, we need the LLM.
        # Let's try to initialize the full graph if possible, but retrieval is the key "Bangla" part.

if __name__ == "__main__":
    test_bangla_rag()
