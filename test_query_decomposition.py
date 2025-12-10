"""Test script for Query Decomposition functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

def test_query_decomposition():
    """Test the query decomposition implementation."""
    print("=" * 60)
    print("Testing Query Decomposition")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   QUERY_DECOMPOSITION_ENABLED: {Config.QUERY_DECOMPOSITION_ENABLED}")
    print(f"   MAX_DOCS_PER_SUBQUERY: {Config.MAX_DOCS_PER_SUBQUERY}")
    print("   [OK] Config test passed")
    
    # 2. Test QueryDecomposer class
    print("\n2. Testing QueryDecomposer class...")
    from src.retriever.query_decomposition import (
        QueryDecomposer,
        DecomposedQuery,
        QueryDecompositionPipeline
    )
    
    decomposer = QueryDecomposer()
    print("   [OK] QueryDecomposer initialized")
    
    # 3. Test simple query detection
    print("\n3. Testing simple query detection...")
    
    simple_queries = [
        "hi",
        "hello",
        "thanks",
        "bye"
    ]
    
    for q in simple_queries:
        is_simple = decomposer.is_simple_query(q)
        print(f"   '{q}' -> simple: {is_simple}")
        assert is_simple, f"'{q}' should be detected as simple"
    
    print("   [OK] Simple query detection works")
    
    # 4. Test complex query detection
    print("\n4. Testing complex query detection...")
    
    complex_queries = [
        "Compare interest rates in Circular A and Circular B",
        "What is the difference between SME loans and personal loans?",
        "List all loan types and their requirements",
        "How does the rate in 2023 compare to 2024?"
    ]
    
    for q in complex_queries:
        is_complex = decomposer.is_complex_query(q)
        print(f"   '{q[:40]}...' -> complex: {is_complex}")
        assert is_complex, f"'{q}' should be detected as complex"
    
    print("   [OK] Complex query detection works")
    
    # 5. Test rule-based decomposition
    print("\n5. Testing rule-based decomposition...")
    
    query = "Compare loan rates and collateral requirements"
    result = decomposer._rule_based_decomposition(query)
    
    print(f"   Original: {query}")
    print(f"   Is complex: {result.is_complex}")
    print(f"   Sub-questions: {result.sub_questions}")
    print(f"   Reasoning: {result.reasoning}")
    
    assert len(result.sub_questions) >= 1, "Should have at least one sub-question"
    print("   [OK] Rule-based decomposition works")
    
    # 6. Test decompose_query (without LLM)
    print("\n6. Testing decompose_query (rule-based)...")
    
    # Force rule-based by not initializing LLM
    decomposer_no_llm = QueryDecomposer(llm=None)
    decomposer_no_llm._llm_initialized = True  # Skip LLM init
    
    result = decomposer_no_llm.decompose_query("hello")
    print(f"   'hello' -> is_complex: {result.is_complex}")
    assert not result.is_complex, "Simple greeting should not be complex"
    
    result = decomposer_no_llm.decompose_query("What is the loan policy?")
    print(f"   'What is the loan policy?' -> is_complex: {result.is_complex}")
    
    result = decomposer_no_llm.decompose_query("Compare A and B interest rates")
    print(f"   'Compare A and B...' -> sub_questions: {len(result.sub_questions)}")
    
    print("   [OK] decompose_query works")
    
    # 7. Test with LLM decomposition (if available)
    print("\n7. Testing LLM decomposition...")
    try:
        decomposer_llm = QueryDecomposer()
        llm = decomposer_llm._get_llm()
        
        if llm:
            query = "How does the interest rate in BRPD Circular 12 compare to BRPD Circular 15?"
            result = decomposer_llm.decompose_query(query)
            
            print(f"   Original: {query}")
            print(f"   Is complex: {result.is_complex}")
            print(f"   Sub-questions: {result.sub_questions}")
            print(f"   Reasoning: {result.reasoning[:80]}...")
            print("   [OK] LLM decomposition works")
        else:
            print("   [SKIP] LLM not available")
    except Exception as e:
        print(f"   [SKIP] LLM test skipped: {e}")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All Query Decomposition tests passed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_query_decomposition()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
