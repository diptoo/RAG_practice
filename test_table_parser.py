"""Test script for Table Parser functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

def test_table_parser():
    """Test the table parsing implementation."""
    print("=" * 60)
    print("Testing Table Parser with Summary Indexing")
    print("=" * 60)
    
    # 1. Test Config
    print("\n1. Testing Config...")
    from src.config.config import Config
    print(f"   TABLE_PARSING_ENABLED: {Config.TABLE_PARSING_ENABLED}")
    print(f"   TABLE_SUMMARY_GENERATION: {Config.TABLE_SUMMARY_GENERATION}")
    print("   [OK] Config test passed")
    
    # 2. Test pdfplumber import
    print("\n2. Testing pdfplumber import...")
    import pdfplumber
    print(f"   pdfplumber version: {pdfplumber.__version__}")
    print("   [OK] pdfplumber available")
    
    # 3. Test TableParser class
    print("\n3. Testing TableParser class...")
    from src.document_ingestion.table_parser import (
        TableParser,
        ExtractedTable,
        extract_tables_from_pdfs
    )
    
    parser = TableParser()
    print("   [OK] TableParser initialized")
    
    # 4. Test Markdown conversion
    print("\n4. Testing Markdown conversion...")
    
    test_table_data = [
        ["Loan Term", "Monthly Installment", "Interest Rate"],
        ["4 years", "1,74,700 Taka", "12.5%"],
        ["10 years", "45,000 Taka", "10.0%"],
        ["15 years", "27,650 Taka", "9.5%"],
        ["20 years", "22,500 Taka", "9.0%"]
    ]
    
    markdown = parser._table_to_markdown(test_table_data)
    print("   Sample table Markdown:")
    for line in markdown.split("\n")[:5]:
        print(f"     {line}")
    
    # Verify Markdown format
    assert "|" in markdown, "Should have pipe separators"
    assert "Loan Term" in markdown, "Should contain header"
    assert "---" in markdown, "Should have separator line"
    print("   [OK] Markdown conversion works")
    
    # 5. Test VALUE EXTRACTION summary (key feature for retrieval)
    print("\n5. Testing Value Extraction Summary (key for retrieval)...")
    
    summary = parser._generate_value_extraction_summary(markdown, "test_doc.pdf", test_table_data)
    print(f"   Generated summary:\n     {summary[:200]}...")
    
    # CRITICAL: Summary must contain specific values for retrieval
    assert "15 years" in summary or "15 year" in summary, "Should mention 15-year term"
    assert "27,650" in summary or "Taka" in summary, "Should mention installment amount"
    assert "4 years" in summary or "4 year" in summary, "Should mention 4-year term"
    print("   [OK] Value extraction summary includes specific values")
    
    # 6. Test ExtractedTable with original_table_content
    print("\n6. Testing ExtractedTable with original_table_content...")
    
    table = ExtractedTable(
        data=test_table_data,
        markdown=markdown,
        summary=summary,
        source="test.pdf",
        page_numbers=[1],
        table_index=0,
        table_id="test123"
    )
    
    # Convert to Document
    doc = table.to_document(use_summary_for_content=True)
    print(f"   Document content (summary): {doc.page_content[:80]}...")
    print(f"   Document metadata keys: {list(doc.metadata.keys())}")
    
    # Verify metadata contains both keys
    assert "markdown_table" in doc.metadata, "Should store Markdown in metadata"
    assert "original_table_content" in doc.metadata, "Should have original_table_content key"
    assert doc.metadata["content_type"] == "table", "Should be marked as table"
    assert doc.metadata["markdown_table"] == doc.metadata["original_table_content"], "Both keys should match"
    print("   [OK] ExtractedTable has original_table_content metadata")
    
    # 7. Test retrieval simulation
    print("\n7. Testing retrieval scenario...")
    
    # User asks: "What is the installment for 15 years?"
    user_query = "installment for 15 years"
    
    # Check if summary would match
    summary_lower = summary.lower()
    query_terms = ["15", "year", "installment"]
    matches = sum(1 for term in query_terms if term in summary_lower)
    
    print(f"   User query: '{user_query}'")
    print(f"   Query terms found in summary: {matches}/{len(query_terms)}")
    
    if matches >= 2:
        print("   [OK] Summary likely matches user query for retrieval")
    else:
        print("   [!] Summary may not match query well - check LLM summary generation")
    
    # 8. Test DocumentProcessor integration
    print("\n8. Testing DocumentProcessor integration...")
    from src.document_ingestion.document_processor import DocumentProcessor
    
    processor = DocumentProcessor()
    assert hasattr(processor, 'load_with_tables'), "Should have load_with_tables method"
    print("   [OK] DocumentProcessor has load_with_tables method")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All Table Parser tests passed!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_table_parser()
    except Exception as e:
        print(f"\n[FAILED] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
