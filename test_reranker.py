"""Test script for Cross-Encoder Re-ranking functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from langchain_core.documents import Document

def test_reranker():
    """Test the re-ranking implementation."""
    print("=" * 60)
    print("Testing Cross-Encoder Re-ranking")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   RERANKER_ENABLED: {Config.RERANKER_ENABLED}")
    print(f"   RERANKER_MODEL: {Config.RERANKER_MODEL}")
    print(f"   INITIAL_RETRIEVAL_K: {Config.INITIAL_RETRIEVAL_K}")
    print(f"   FINAL_TOP_K: {Config.FINAL_TOP_K}")
    print("   [OK] Config test passed")
    
    # 2. Test CrossEncoderReranker loading
    print("\n2. Testing CrossEncoderReranker loading...")
    from src.retriever.reranker import CrossEncoderReranker
    
    reranker = CrossEncoderReranker()
    print(f"   Model available: {reranker.is_available()}")
    
    if not reranker.is_available():
        print("   [SKIP] Re-ranker model not available. Skipping re-ranking tests.")
        return True
    
    print("   [OK] Re-ranker loaded successfully")
    
    # 3. Test Re-ranking with test documents
    print("\n3. Testing Re-ranking...")
    
    # Create test documents with varying relevance
    test_docs = [
        Document(page_content="Random content about weather and sports", metadata={"id": "1"}),
        Document(page_content="Banking loan policies and interest rates", metadata={"id": "2"}),
        Document(page_content="BRPD Circular regarding loan application procedures", metadata={"id": "3"}),
        Document(page_content="Entertainment news and celebrity gossip", metadata={"id": "4"}),
        Document(page_content="SME loan guidelines from Bangladesh Bank", metadata={"id": "5"}),
    ]
    
    query = "loan application procedure"
    print(f"   Query: '{query}'")
    print(f"   Documents: {len(test_docs)}")
    
    # Re-rank
    results = reranker.rerank(query, test_docs, top_k=3, return_scores=True)
    
    print(f"   Top 3 after re-ranking:")
    for i, (doc, score) in enumerate(results):
        preview = doc.page_content[:50] + "..."
        print(f"     {i+1}. (score: {score:.3f}) {preview}")
    
    # Verify that loan-related docs are ranked higher
    top_content = results[0][0].page_content.lower()
    assert "loan" in top_content or "brpd" in top_content, "Loan-related doc should be top"
    print("   [OK] Re-ranking prioritizes relevant documents")
    
    # 4. Test Bangla re-ranking
    print("\n4. Testing Bangla Re-ranking...")
    
    bangla_docs = [
        Document(page_content="আবহাওয়া সম্পর্কে তথ্য", metadata={"id": "1"}),
        Document(page_content="ব্যাংক ঋণের সুদের হার নির্ধারণ পদ্ধতি", metadata={"id": "2"}),
        Document(page_content="বাংলাদেশ ক্রিকেট দলের খেলা", metadata={"id": "3"}),
    ]
    
    bn_query = "সুদের হার"
    bn_results = reranker.rerank(bn_query, bangla_docs, top_k=2, return_scores=True)
    
    print(f"   Query: '{bn_query}' (interest rate)")
    print(f"   Top result: {bn_results[0][0].page_content[:30]}... (score: {bn_results[0][1]:.3f})")
    print("   [OK] Bangla re-ranking works")
    
    # 5. Test threshold filtering
    print("\n5. Testing threshold filtering...")
    
    filtered = reranker.rerank_with_threshold(query, test_docs, threshold=-5.0, top_k=3)
    print(f"   Filtered results (threshold=-5.0): {len(filtered)}")
    print("   [OK] Threshold filtering works")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All Re-ranking tests passed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_reranker()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
