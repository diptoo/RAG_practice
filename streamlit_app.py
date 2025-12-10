"""Streamlit UI for Agentic RAG System - Simplified Version"""

import streamlit as st
from pathlib import Path
import sys
import time
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

# Page configuration
st.set_page_config(
    page_title="🤖 RAG Search (Bangla Supported)",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Hind Siliguri', sans-serif;
    }
    
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .stButton > button {
        width: 100%;
    }
    /* Hide the default Streamlit header */
    header {visibility: hidden;}
    /* Custom title style */
    .custom-title {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 2rem;
        background: linear-gradient(45deg, #4CAF50, #2E7D32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Hind Siliguri', sans-serif;
    }
    </style>
""", unsafe_allow_html=True)

def init_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'messages' not in st.session_state:
        st.session_state.messages = []

@st.cache_resource
def initialize_rag():
    """Initialize the RAG system with Parent Document Retrieval (cached)"""
    try:
        # Initialize components
        llm = Config.get_llm()
        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        vector_store = VectorStore()
        
        # Load documents directly from 'data' folder
        data_dir = "data"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
        documents = doc_processor.load_from_pdf_dir(data_dir)
        
        if not documents:
            return None, 0, 0

        # Use Parent Document Retrieval (Small-to-Big strategy)
        # This handles parent/child splitting internally:
        # - Parent chunks: ~2000 tokens (for context)
        # - Child chunks: ~400 tokens (for search)
        vector_store.create_parent_document_vectorstore(documents)
        
        # Get stats for display
        if vector_store.parent_store:
            stats = vector_store.parent_store.get_stats()
            num_parent_chunks = stats["num_parent_chunks"]
            num_child_chunks = stats["num_child_chunks"]
        else:
            num_parent_chunks = 0
            num_child_chunks = 0
        
        # Build graph
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()
        
        return graph_builder, num_parent_chunks, num_child_chunks
    except Exception as e:
        st.error(f"Failed to initialize: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, 0, 0

def main():
    """Main application"""
    init_session_state()
    
    # Sidebar for System Status
    with st.sidebar:
        st.title("⚙️ System Status")
        
        # Auto-load info
        st.info("System automatically loads PDFs from the 'data' folder.")
        
        if st.button("🔄 Reload Data"):
            with st.spinner("Reloading documents..."):
                # Clear cache to force reload
                st.cache_resource.clear()
                rag_system, num_parent, num_child = initialize_rag()
                if rag_system:
                    st.session_state.rag_system = rag_system
                    st.session_state.initialized = True
                    st.success(f"✅ System Online\n\n📦 {num_parent} parent chunks\n🔍 {num_child} child chunks indexed")
                else:
                    st.warning("No documents found in 'data' folder or processing failed.")
        
        # Auto-initialize on first run if not initialized
        if not st.session_state.initialized and st.session_state.rag_system is None:
             with st.spinner("Initializing system with Parent Document Retrieval..."):
                rag_system, num_parent, num_child = initialize_rag()
                if rag_system:
                    st.session_state.rag_system = rag_system
                    st.session_state.initialized = True
                    st.session_state.num_parent_chunks = num_parent
                    st.session_state.num_child_chunks = num_child
                    st.rerun() # Rerun to update UI state
        
        if st.session_state.initialized:
             st.success("✅ System Ready")
             if st.button("🗑️ Clear Conversation"):
                st.session_state.messages = []
                st.rerun()
                
        st.markdown("---")
        st.markdown("### 📚 Knowledge Base")
        st.caption("Place your PDF documents in the `data` folder and click 'Reload Data' to update.")

    # Main Chat Interface
    st.markdown('<p class="custom-title">🤖 RAG Assistant</p>', unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "source_documents" in message:
                with st.expander("📄 Source Documents"):
                    for i, doc in enumerate(message["source_documents"], 1):
                        st.markdown(f"**Source {i}**")
                        # Clean up text by replacing newlines with spaces
                        clean_content = doc.page_content.replace('\n', ' ').replace('  ', ' ')
                        st.caption(clean_content[:300] + "...")
                        st.markdown("---")

    # Chat input
    if prompt := st.chat_input("Ask a question about the documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        if st.session_state.rag_system:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    start_time = time.time()
                    result = st.session_state.rag_system.run(prompt)
                    elapsed_time = time.time() - start_time
                    
                    response_content = result['answer']
                    st.markdown(response_content)
                    
                    # Show sources
                    if result.get('retrieved_docs'):
                        with st.expander("📄 Source Documents"):
                            for i, doc in enumerate(result['retrieved_docs'], 1):
                                st.markdown(f"**Source {i}**")
                                # Clean up text by replacing newlines with spaces
                                clean_content = doc.page_content.replace('\n', ' ').replace('  ', ' ')
                                st.caption(clean_content[:300] + "...")
                                st.markdown("---")
                        
                    st.caption(f"⏱️ Response time: {elapsed_time:.2f}s")
                    
                    # Add assistant message to history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response_content,
                        "source_documents": result.get('retrieved_docs', [])
                    })
        else:
            st.error("System is not initialized. Please ensure documents are in 'data' folder and system is loaded.")

if __name__ == "__main__":
    main()