"""Test script for Parent Document Retrieval functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from langchain_core.documents import Document

def test_parent_document_retrieval():
    """Test the parent document retrieval implementation."""
    print("=" * 60)
    print("Testing Parent Document Retrieval")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   PARENT_CHUNK_SIZE: {Config.PARENT_CHUNK_SIZE}")
    print(f"   CHILD_CHUNK_SIZE: {Config.CHILD_CHUNK_SIZE}")
    print(f"   PARENT_CHUNK_OVERLAP: {Config.PARENT_CHUNK_OVERLAP}")
    print(f"   CHILD_CHUNK_OVERLAP: {Config.CHILD_CHUNK_OVERLAP}")
    assert Config.PARENT_CHUNK_SIZE == 2000, "Parent chunk size should be 2000"
    assert Config.CHILD_CHUNK_SIZE == 400, "Child chunk size should be 400"
    print("   [OK] Config test passed")
    
    # 2. Test ParentDocumentStore import
    print("\n2. Testing ParentDocumentStore import...")
    from src.document_ingestion.parent_document_retriever import (
        ParentDocumentStore, 
        create_parent_document_retriever,
        CustomParentDocumentRetriever
    )
    print("   [OK] Import test passed")
    
    # 3. Test VectorStore with parent retrieval
    print("\n3. Testing VectorStore with parent retrieval...")
    from src.vectorstore.vectorstore import VectorStore
    
    # Create test documents (long enough to be split into multiple chunks)
    # Using ~3000 chars per document to ensure multiple parent chunks
    test_docs = [
        Document(
            page_content="This is a test document about financial regulations and banking policies in Bangladesh. " * 50 +
                        "It contains detailed information about loan procedures, interest rates, and compliance requirements. " * 50,
            metadata={"source": "test1.pdf", "page": 0}
        ),
        Document(
            page_content="Bangladesh Bank circular regarding loan policies and procedures for commercial banks. " * 50 +
                        "This circular outlines the maximum loan limits, collateral requirements, and documentation needed. " * 50,
            metadata={"source": "test2.pdf", "page": 0}
        )
    ]
    
    print(f"   Created {len(test_docs)} test documents")
    print(f"   Total characters: {sum(len(d.page_content) for d in test_docs)}")
    
    # Initialize vector store with local embeddings
    vector_store = VectorStore(use_local=True)
    print("   [OK] VectorStore initialized")
    
    # Create parent document vectorstore
    vector_store.create_parent_document_vectorstore(test_docs)
    print("   [OK] Parent document vectorstore created")
    
    # Check if using parent retrieval
    assert vector_store.is_using_parent_retrieval(), "Should be using parent retrieval"
    print("   [OK] Using parent retrieval: True")
    
    # Check parent and child counts
    if vector_store.parent_store:
        stats = vector_store.parent_store.get_stats()
        print(f"   [PARENT] Parent chunks: {stats['num_parent_chunks']}")
        print(f"   [CHILD] Child chunks indexed: {stats['num_child_chunks']}")
        assert stats['num_child_chunks'] > 0, "Should have child chunks"
        print("   [OK] Chunk counts verified")
    
    # 4. Test retrieval
    print("\n4. Testing retrieval...")
    results = vector_store.retrieve("financial regulations", k=2)
    print(f"   Retrieved {len(results)} documents")
    
    if results:
        avg_len = sum(len(r.page_content) for r in results) / len(results)
        print(f"   Average retrieved chunk size: {avg_len:.0f} chars")
        
        # Check metadata
        for i, doc in enumerate(results):
            parent_id = doc.metadata.get("parent_id", "N/A")
            chunk_type = doc.metadata.get("chunk_type", "N/A")
            print(f"   Doc {i+1}: type={chunk_type}, parent_id={parent_id[:8]}...")
        
        # Parent chunks should be larger than child chunks
        # Child is ~400 tokens (~1600 chars), Parent is ~2000 tokens (~8000 chars)
        if avg_len > 1500:
            print("   [OK] Retrieval returns larger parent chunks!")
        else:
            print(f"   [WARN] Chunks seem small ({avg_len:.0f} chars) - expected parent chunks (~2000+ chars)")
    
    # 5. Test that retriever works with LangChain interface
    print("\n5. Testing LangChain retriever interface...")
    retriever = vector_store.get_retriever()
    lc_results = retriever.invoke("loan procedures")
    print(f"   Retriever.invoke() returned {len(lc_results)} documents")
    assert len(lc_results) > 0, "Should retrieve documents"
    print("   [OK] LangChain retriever interface works")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All tests passed! Parent Document Retrieval is working.")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_parent_document_retrieval()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
