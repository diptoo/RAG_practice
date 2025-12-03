
try:
    import pytesseract
    print("pytesseract imported successfully")
except ImportError as e:
    print(f"Failed to import pytesseract: {e}")

try:
    import pdf2image
    print("pdf2image imported successfully")
except ImportError as e:
    print(f"Failed to import pdf2image: {e}")

try:
    import PIL
    print("PIL imported successfully")
except ImportError as e:
    print(f"Failed to import PIL: {e}")
