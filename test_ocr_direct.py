
import sys
print("DEBUG: Script started", file=sys.stderr)

from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))
print("DEBUG: Path added", file=sys.stderr)

try:
    from src.document_ingestion.document_processor import DocumentProcessor
    print("DEBUG: Import successful", file=sys.stderr)
except Exception as e:
    print(f"DEBUG: Import failed: {e}", file=sys.stderr)
    sys.exit(1)

def test_ocr():
    print("DEBUG: Starting test_ocr function", file=sys.stderr)
    try:
        processor = DocumentProcessor()
        print(f"DEBUG: Processor initialized", file=sys.stderr)
        
        pdf_path = Path("data/nov242025dfiml22.pdf")
        print(f"DEBUG: Testing {pdf_path}", file=sys.stderr)
        
        docs = processor.load_from_pdf(pdf_path)
        print(f"DEBUG: Loaded {len(docs)} docs", file=sys.stderr)
        
        if docs:
            print("--- Content Snippet ---")
            print(docs[0].page_content[:100].encode('utf-8', errors='replace').decode('utf-8'))
            print("-----------------------")
            
    except Exception as e:
        print(f"DEBUG: Error in test: {e}", file=sys.stderr)

if __name__ == "__main__":
    test_ocr()
