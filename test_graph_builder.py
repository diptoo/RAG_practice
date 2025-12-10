
import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder
from src.config.config import Config

def test_graph_builder():
    print("Testing GraphBuilder...")
    try:
        # 1. Setup components (mock or real)
        print("Initializing components...")
        llm = Config.get_llm()
        doc_processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
        
        # Load a small doc to have something
        docs = doc_processor.load_from_pdf_dir("data")
        if not docs:
            print("No docs found, creating dummy doc")
            from langchain_core.documents import Document
            docs = [Document(page_content="This is a test document.", metadata={"source": "test"})]
            
        chunks = doc_processor.split_documents(docs)
        vector_store = VectorStore(use_local=True)
        vector_store.create_vectorstore(chunks)
        
        # 2. Initialize GraphBuilder
        print("Initializing GraphBuilder...")
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        
        # 3. Build Graph
        print("Building graph...")
        graph = graph_builder.build()
        print("Graph built successfully.")
        
        # 4. Run Graph
        print("Running graph...")
        result = graph_builder.run("test question")
        print("Graph run result:", result)
        
    except Exception as e:
        print(f"GraphBuilder test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_graph_builder()
