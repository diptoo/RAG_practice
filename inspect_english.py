
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor

def inspect_english_pdf():
    processor = DocumentProcessor()
    # Force UTF-8 for stdout
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')

    pdf_path = Path("data/bb_circular.pdf")
    
    print(f"Processing {pdf_path}...")
    try:
        docs = processor.load_from_pdf(pdf_path)
        if docs:
            print(f"Loaded {len(docs)} pages.")
            content = docs[0].page_content
            print("--- Content Snippet ---")
            print(content[:1000])
            with open("bb_content.txt", "w", encoding="utf-8") as f:
                f.write(content)
            print("-----------------------")
            
            # Check if it looks like valid English
            # Simple heuristic: count common words
            common_words = {'the', 'and', 'of', 'to', 'in', 'is', 'that', 'for'}
            words = set(content.lower().split())
            found_words = words.intersection(common_words)
            print(f"Common English words found: {found_words}")
            
        else:
            print("No text extracted.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_english_pdf()
