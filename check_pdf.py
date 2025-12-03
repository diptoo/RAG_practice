
from langchain_community.document_loaders import PyPDFLoader
import sys

def check_pdf():
    file_path = "data/Instruction Circular-1369-25.pdf"
    print(f"Checking {file_path}...")
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        print(f"Loaded {len(docs)} pages.")
        
        total_text = ""
        for i, doc in enumerate(docs):
            text = doc.page_content.strip()
            print(f"Page {i+1} text length: {len(text)}")
            total_text += text
            
        print(f"Total text length: {len(total_text)}")
        
        if len(total_text) < 100:
            print("CONCLUSION: File is likely image-based or empty.")
        else:
            print("CONCLUSION: File has text.")
            
    except Exception as e:
        print(f"Error loading PDF: {e}")

if __name__ == "__main__":
    check_pdf()
