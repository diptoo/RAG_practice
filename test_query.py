
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.nodes.reactnode import RAGNodes
from src.state.rag_state import RAGState
from src.config.config import Config

def test_query():
    # Force UTF-8 for stdout
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
        
    print("--- Testing Specific Query ---")
    
    # 1. Load Documents
    print("Loading documents from 'data' folder...")
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    docs = processor.load_from_pdf_dir("data")
    chunks = processor.split_documents(docs)
    print(f"Total Chunks: {len(chunks)}")
    
    print("\n--- Document Text Lengths ---")
    with open("text_lengths.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            msg = f"Chunk {i} Source: {chunk.metadata.get('source')} - Length: {len(chunk.page_content)}"
            print(msg)
            f.write(msg + "\n")

    
    # Debug: Search for keywords in chunks
    keywords = ["Kotipoti", "kotipoti", "কোটিপতি", "scheme", "Scheme"]
    print(f"\n--- Searching for keywords: {keywords} ---")
    found_count = 0
    with open("search_results.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            content = chunk.page_content
            for kw in keywords:
                if kw in content:
                    msg = f"Found '{kw}' in Chunk {i} (Source: {chunk.metadata.get('source')})\nPreview: {content[:200]}...\n"
                    print(msg)
                    f.write(msg + "\n")
                    found_count += 1
                    break # Found one keyword in this chunk, move to next
        f.write(f"Total chunks containing keywords: {found_count}\n")
    print(f"Total chunks containing keywords: {found_count}")
    
    # 2. Vector Store
    print("Creating vector store...")
    vector_store = VectorStore(use_local=True) 
    vector_store.create_vectorstore(chunks)
    
    # 3. Initialize RAG Nodes (Agent)
    print("Initializing Agent...")
    llm = Config.get_llm()
    rag_nodes = RAGNodes(retriever=vector_store.get_retriever(), llm=llm)
    
    # 4. Run Query
    query = "can you calculate interest rate if i close my 6 years tenure after 2 years? janata bank kotipoti deposit scheme"
    print(f"\nQuery: {query}")
    
    state = RAGState(question=query)
    
    # We need to simulate the graph flow or just call generate_answer directly
    # generate_answer in reactnode.py handles the agent invocation
    final_state = rag_nodes.generate_answer(state)
    
    print("\n--- Answer ---")
    print(final_state.answer)
    
    with open("test_result.txt", "w", encoding="utf-8") as f:
        f.write(final_state.answer)
    
    print("\n--- Retrieved Docs (from agent trace if available, otherwise checking retriever directly) ---")
    pass

if __name__ == "__main__":
    test_query()
