
import sys
import os
from pathlib import Path

def test_ocr_imports():
    print("Testing OCR imports...")
    print(f"sys.path: {sys.path}")
    with open("debug_path.txt", "w") as f:
        f.write(str(sys.path))
    
    # Add local poppler to PATH (copy logic from document_processor)
    project_root = Path(__file__).parent
    poppler_path = project_root / "poppler" / "poppler-24.08.0" / "Library" / "bin"
    if poppler_path.exists():
        os.environ["PATH"] += os.pathsep + str(poppler_path)
        print(f"Added local poppler to PATH: {poppler_path}")
    else:
        print(f"Poppler path not found: {poppler_path}")

    try:
        import pytesseract
        print(f"pytesseract imported: {pytesseract}")
    except ImportError as e:
        print(f"pytesseract import failed: {e}")

    try:
        from pdf2image import convert_from_path
        print(f"pdf2image imported: {convert_from_path}")
        
        # Try to run pdf2image check
        from pdf2image.exceptions import PDFInfoNotInstalledError
        try:
            # Try to get info from a dummy file or check if poppler is found
            # pdf2image doesn't have a direct 'check' function, but we can try to run on a non-existent file and check error
            pass
        except Exception as e:
            print(f"pdf2image check: {e}")
            
    except ImportError as e:
        print(f"pdf2image import failed: {e}")

if __name__ == "__main__":
    test_ocr_imports()
