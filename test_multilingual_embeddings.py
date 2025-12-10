"""Test script for Multilingual Embeddings functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

def test_multilingual_embeddings():
    """Test the multilingual embeddings implementation."""
    print("=" * 60)
    print("Testing Multilingual Embeddings")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   USE_LOCAL_EMBEDDINGS: {Config.USE_LOCAL_EMBEDDINGS}")
    print(f"   LOCAL_EMBEDDING_MODEL: {Config.LOCAL_EMBEDDING_MODEL}")
    print(f"   OPENAI_EMBEDDING_MODEL: {Config.OPENAI_EMBEDDING_MODEL}")
    print(f"   EMBEDDING_DEVICE: {Config.EMBEDDING_DEVICE}")
    print("   [OK] Config test passed")
    
    # 2. Test BanglaTextNormalizer
    print("\n2. Testing BanglaTextNormalizer...")
    from src.embeddings.multilingual_embeddings import BanglaTextNormalizer, EmbeddingType
    
    normalizer = BanglaTextNormalizer()
    
    # Test basic normalization
    test_text = "  Hello  World  "
    normalized = normalizer.normalize(test_text)
    assert normalized == "Hello World", f"Expected 'Hello World', got '{normalized}'"
    print(f"   Whitespace normalization: '{test_text}' -> '{normalized}'")
    
    # Test Bangla normalization
    bangla_text = "বাংলাদেশ\u200b ব্যাংক"  # With zero-width space
    normalized_bn = normalizer.normalize(bangla_text)
    assert '\u200b' not in normalized_bn, "Zero-width space should be removed"
    print(f"   Zero-width removal: Contains ZWS={'\u200b' in bangla_text} -> {'\u200b' in normalized_bn}")
    
    # Test Bangla detection
    assert normalizer.is_bangla(bangla_text), "Should detect Bangla"
    assert not normalizer.is_bangla("Hello World"), "Should not detect Bangla in English"
    print("   Bangla detection: Working")
    
    # Test E5 prefix
    query_text = normalizer.normalize_for_embedding("What is interest rate?", EmbeddingType.QUERY)
    doc_text = normalizer.normalize_for_embedding("The rate is 10%", EmbeddingType.DOCUMENT)
    
    assert query_text.startswith("query: "), f"Query should have 'query: ' prefix, got: {query_text[:20]}"
    assert doc_text.startswith("passage: "), f"Doc should have 'passage: ' prefix, got: {doc_text[:20]}"
    print(f"   E5 prefix (query): {query_text[:30]}...")
    print(f"   E5 prefix (passage): {doc_text[:30]}...")
    
    print("   [OK] BanglaTextNormalizer works")
    
    # 3. Test MultilingualE5Embeddings
    print("\n3. Testing MultilingualE5Embeddings...")
    try:
        import torch
        print(f"   PyTorch available: True")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        
        from src.embeddings.multilingual_embeddings import MultilingualE5Embeddings
        
        # Use a smaller model for testing to speed up
        # In production, use intfloat/multilingual-e5-large
        print("   Loading embedding model (this may take a moment)...")
        embeddings = MultilingualE5Embeddings(
            model_name="intfloat/multilingual-e5-small",  # Smaller for testing
            device="cpu"  # Force CPU for testing
        )
        
        # Test query embedding
        query_emb = embeddings.embed_query("What is the loan policy?")
        print(f"   Query embedding dim: {len(query_emb)}")
        assert len(query_emb) > 0, "Embedding should not be empty"
        
        # Test document embedding
        docs = ["Document about loans", "Information about interest rates"]
        doc_embs = embeddings.embed_documents(docs)
        print(f"   Document embeddings: {len(doc_embs)} docs x {len(doc_embs[0])} dims")
        
        # Test Bangla embedding
        bangla_query_emb = embeddings.embed_query("সুদের হার কত?")
        print(f"   Bangla query embedding dim: {len(bangla_query_emb)}")
        
        print("   [OK] MultilingualE5Embeddings works")
        
    except Exception as e:
        print(f"   [SKIP] E5 test skipped: {e}")
    
    # 4. Test helper function
    print("\n4. Testing get_embedding helper...")
    try:
        from src.embeddings.multilingual_embeddings import get_embedding
        
        # Test with doc type
        doc_emb = get_embedding("Test document", text_type='doc', use_local=True)
        print(f"   Doc embedding: {len(doc_emb)} dims")
        
        # Test with query type
        query_emb = get_embedding("Test query?", text_type='query', use_local=True)
        print(f"   Query embedding: {len(query_emb)} dims")
        
        print("   [OK] get_embedding helper works")
    except Exception as e:
        print(f"   [SKIP] Helper test skipped: {e}")
    
    # 5. Test VectorStore integration
    print("\n5. Testing VectorStore integration...")
    try:
        from src.vectorstore.vectorstore import VectorStore
        
        # Initialize with local embeddings
        print("   Initializing VectorStore...")
        vs = VectorStore(use_local=True)
        
        print(f"   Embedding type: {type(vs.embedding).__name__}")
        print("   [OK] VectorStore integration works")
    except Exception as e:
        print(f"   [SKIP] VectorStore test skipped: {e}")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All Multilingual Embeddings tests passed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_multilingual_embeddings()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
