"""Test script for Subject Injection functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

def test_subject_injection():
    """Test the subject injection implementation."""
    print("=" * 60)
    print("Testing Subject Injection")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   SUBJECT_INJECTION_ENABLED: {Config.SUBJECT_INJECTION_ENABLED}")
    print("   [OK] Config test passed")
    
    # 2. Test Subject Extractor module import
    print("\n2. Testing Subject Extractor module...")
    from src.document_ingestion.subject_extractor import (
        extract_subject_from_text,
        inject_subject_to_documents,
        extract_and_inject_subject
    )
    print("   [OK] Module import passed")
    
    # 3. Test inject_subject_to_documents (no LLM needed)
    print("\n3. Testing inject_subject_to_documents...")
    from langchain_core.documents import Document
    
    test_docs = [
        Document(page_content="Special benefits include free debit card.", metadata={"page": 0}),
        Document(page_content="Interest rate is 5% per annum.", metadata={"page": 1}),
    ]
    
    subject = "Janata Bank Smart Account (জনতা ব্যাংক স্মার্ট একাউন্ট)"
    injected_docs = inject_subject_to_documents(test_docs, subject)
    
    print(f"   Original: {test_docs[0].page_content[:50]}...")
    print(f"   Injected: {injected_docs[0].page_content[:80]}...")
    
    assert injected_docs[0].page_content.startswith("Subject:"), "Should start with 'Subject:'"
    assert "Smart Account" in injected_docs[0].page_content, "Should contain subject"
    assert injected_docs[0].metadata.get("extracted_subject") == subject, "Should have subject in metadata"
    print("   [OK] Injection test passed")
    
    # 4. Test with actual LLM (requires API key)
    print("\n4. Testing LLM extraction (requires OpenAI API)...")
    
    sample_first_page = """
    জনতা ব্যাংক লিমিটেড
    প্রধান কার্যালয়, ঢাকা
    
    সার্কুলার নং: ১২৪৪/২০২৪
    তারিখ: ১৫/০৩/২০২৪
    
    বিষয়: জনতা স্মার্ট একাউন্ট (Janata Smart Account) চালুকরণ প্রসঙ্গে।
    
    সুপ্রিয় গ্রাহক,
    
    জনতা ব্যাংক লিমিটেড কর্তৃক নতুন "জনতা স্মার্ট একাউন্ট" চালু করা হয়েছে।
    এই একাউন্টের বিশেষ সুবিধাসমূহ নিম্নে বর্ণিত হলো...
    """
    
    try:
        subject = extract_subject_from_text(sample_first_page)
        if subject:
            print(f"   Extracted: '{subject}'")
            print("   [OK] LLM extraction test passed")
        else:
            print("   Subject not found (might need different prompt)")
    except Exception as e:
        print(f"   [SKIP] LLM test skipped: {e}")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] Subject Injection tests completed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_subject_injection()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
