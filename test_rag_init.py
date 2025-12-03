
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

try:
    from src.document_ingestion.document_processor import DocumentProcessor
    from src.vectorstore.vectorstore import VectorStore
    from src.config.config import Config
    
    print("Imports successful")
    
    # Initialize DocumentProcessor
    doc_processor = DocumentProcessor()
    print("DocumentProcessor initialized")
    
    # Initialize VectorStore (local mode to avoid API key issues during test if not set)
    # But wait, the code defaults to OpenAI if key present, else local.
    # Let's just try initializing it.
    vector_store = VectorStore(use_local=True)
    print("VectorStore initialized")
    
    print("Basic initialization test passed")
    
except Exception as e:
    print(f"Test failed: {e}")
    import traceback
    traceback.print_exc()
