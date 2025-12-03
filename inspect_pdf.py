
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor

def inspect_pdf():
    processor = DocumentProcessor()
    pdf_path = Path("data/bb_circular.pdf")
    
    if not pdf_path.exists():
        print(f"Error: {pdf_path} not found")
        return

    print(f"Processing {pdf_path}...")
    try:
        docs = processor.load_from_pdf(pdf_path)
        if docs:
            print(f"Loaded {len(docs)} pages.")
            # Print first 500 chars to help me formulate a question
            print("--- Content Snippet ---")
            print(docs[0].page_content[:1000])
            print("-----------------------")
        else:
            print("No text extracted.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_pdf()
