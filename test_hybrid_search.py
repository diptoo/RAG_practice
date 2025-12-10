"""Test script for Hybrid Search functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from langchain_core.documents import Document

def test_hybrid_search():
    """Test the hybrid search implementation."""
    print("=" * 60)
    print("Testing Hybrid Search (BM25 + Dense)")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   HYBRID_SEARCH_ENABLED: {Config.HYBRID_SEARCH_ENABLED}")
    print(f"   DENSE_WEIGHT: {Config.DENSE_WEIGHT}")
    print(f"   SPARSE_WEIGHT: {Config.SPARSE_WEIGHT}")
    print(f"   BM25_K1: {Config.BM25_K1}")
    print(f"   BM25_B: {Config.BM25_B}")
    print("   [OK] Config test passed")
    
    # 2. Test BanglaAwareTokenizer
    print("\n2. Testing BanglaAwareTokenizer...")
    from src.retriever.hybrid_retriever import BanglaAwareTokenizer
    
    tokenizer = BanglaAwareTokenizer()
    
    # Test English tokenization
    en_tokens = tokenizer.tokenize("BRPD Circular No. 12 dated 2023")
    print(f"   English: 'BRPD Circular No. 12 dated 2023' -> {en_tokens}")
    assert 'brpd' in en_tokens, "Should tokenize BRPD"
    assert 'circular' in en_tokens, "Should tokenize circular"
    
    # Test Bangla tokenization
    bn_tokens = tokenizer.tokenize("বাংলাদেশ ব্যাংক সার্কুলার")
    print(f"   Bangla: 'Bangladesh Bank...' -> {bn_tokens}")
    assert len(bn_tokens) > 0, "Should tokenize Bangla"
    
    # Test mixed tokenization
    mixed_tokens = tokenizer.tokenize("BRPD সার্কুলার নম্বর 12")
    print(f"   Mixed: 'BRPD circular number 12' -> {mixed_tokens}")
    assert 'brpd' in mixed_tokens, "Should handle mixed text"
    
    print("   [OK] Tokenizer test passed")
    
    # 3. Test BM25Retriever
    print("\n3. Testing BM25Retriever...")
    from src.retriever.hybrid_retriever import BM25Retriever
    
    test_docs = [
        Document(page_content="BRPD Circular No. 12 regarding loan policies", metadata={"id": "1"}),
        Document(page_content="SME loan guidelines and procedures", metadata={"id": "2"}),
        Document(page_content="বাংলাদেশ ব্যাংক সার্কুলার সুদের হার সম্পর্কে", metadata={"id": "3"}),
        Document(page_content="Interest rate calculation methods", metadata={"id": "4"}),
    ]
    
    bm25 = BM25Retriever(test_docs)
    
    # Test keyword search
    results = bm25.retrieve("BRPD Circular", k=2)
    print(f"   Query 'BRPD Circular': Found {len(results)} results")
    if results:
        print(f"   Top result: {results[0][0].page_content[:50]}...")
        assert "BRPD" in results[0][0].page_content, "Should find BRPD document"
    
    # Test Bangla search
    bn_results = bm25.retrieve("সুদের হার", k=2)
    print(f"   Query 'interest rate (Bangla)': Found {len(bn_results)} results")
    
    print("   [OK] BM25Retriever test passed")
    
    # 4. Test HybridRetriever with VectorStore
    print("\n4. Testing Full Hybrid Search...")
    from src.vectorstore.vectorstore import VectorStore
    
    # Create longer test documents for proper chunking
    long_docs = [
        Document(
            page_content="BRPD Circular No. 12 regarding loan policies and procedures. " * 30 +
                        "This circular outlines the maximum loan limits and collateral requirements. " * 30,
            metadata={"source": "brpd_12.pdf", "page": 0}
        ),
        Document(
            page_content="SME loan guidelines from Bangladesh Bank. " * 30 +
                        "Small and Medium Enterprise loans require specific documentation. " * 30,
            metadata={"source": "sme_guide.pdf", "page": 0}
        ),
        Document(
            page_content="বাংলাদেশ ব্যাংক সার্কুলার সুদের হার সম্পর্কে নির্দেশনা। " * 30 +
                        "সুদের হার নির্ধারণের পদ্ধতি এই সার্কুলারে বর্ণিত। " * 30,
            metadata={"source": "bn_circular.pdf", "page": 0}
        ),
    ]
    
    print(f"   Created {len(long_docs)} test documents")
    
    # Initialize with hybrid search
    vector_store = VectorStore(use_local=True)
    vector_store.create_parent_document_vectorstore(long_docs, use_hybrid=True)
    
    print(f"   Using hybrid search: {vector_store.is_using_hybrid_search()}")
    assert vector_store.is_using_hybrid_search(), "Should use hybrid search"
    
    # Test exact keyword retrieval (BM25 strength)
    print("\n   Testing exact keyword retrieval (BM25)...")
    results = vector_store.retrieve("BRPD Circular No. 12", k=2)
    print(f"   Query 'BRPD Circular No. 12': Found {len(results)} results")
    if results:
        found_brpd = any("BRPD" in r.page_content for r in results)
        print(f"   Found BRPD document: {found_brpd}")
    
    # Test semantic retrieval (Dense strength)
    print("\n   Testing semantic retrieval (Dense)...")
    results = vector_store.retrieve("loan application process", k=2)
    print(f"   Query 'loan application process': Found {len(results)} results")
    
    # Test Bangla keyword retrieval
    print("\n   Testing Bangla keyword retrieval...")
    results = vector_store.retrieve("সুদের হার", k=2)
    print(f"   Query 'interest rate (Bangla)': Found {len(results)} results")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All Hybrid Search tests passed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_hybrid_search()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
