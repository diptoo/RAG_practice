
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor

def verify_pdfs():
    processor = DocumentProcessor()
    data_dir = Path("data")
    
    pdf_files = list(data_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {data_dir}")
    
    for pdf_file in pdf_files:
        print(f"\n--- Processing {pdf_file.name} ---")
        try:
            docs = processor.load_from_pdf(pdf_file)
            print(f"Loaded {len(docs)} pages/chunks.")
            if docs:
                # Print first 200 chars of first page to verify content
                content = docs[0].page_content
                print(f"Snippet: {content[:200]}...")
                
                # Simple language check
                bangla_chars = sum(1 for c in content if '\u0980' <= c <= '\u09ff')
                if bangla_chars > 10:
                    print("Detected Language: Bangla (likely)")
                else:
                    print("Detected Language: English/Other")
            else:
                print("No text extracted.")
        except Exception as e:
            print(f"Failed to process {pdf_file.name}: {e}")

if __name__ == "__main__":
    verify_pdfs()
