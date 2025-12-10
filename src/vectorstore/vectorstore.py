"""Vector store module for document embedding and retrieval"""

from typing import List, Optional
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

from src.config.config import Config

class VectorStore:
    """Manages vector store operations with support for Parent Document Retrieval"""
    
    def __init__(self, use_local: bool = None):
        """
        Initialize vector store with multilingual embeddings.
        
        Args:
            use_local: If True, use local HuggingFace embeddings (multilingual-e5-large).
                       If False, use OpenAI (text-embedding-3-large).
                       If None, use Config.USE_LOCAL_EMBEDDINGS.
        """
        # Determine embedding type
        if use_local is None:
            use_local = Config.USE_LOCAL_EMBEDDINGS
        
        # Check if OpenAI API key is available
        api_key = os.getenv("OPENAI_API_KEY")
        
        if use_local:
            print("Using multilingual E5 embeddings with E5 prefix handling...")
            try:
                from src.embeddings.multilingual_embeddings import MultilingualE5Embeddings
                
                self.embedding = MultilingualE5Embeddings(
                    model_name=Config.LOCAL_EMBEDDING_MODEL,
                    device=Config.EMBEDDING_DEVICE
                )
            except Exception as e:
                print(f"Failed to load multilingual E5: {e}")
                print("Falling back to standard HuggingFace embeddings...")
                from langchain_community.embeddings import HuggingFaceEmbeddings
                self.embedding = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
                )
        else:
            if not api_key:
                raise ValueError("OpenAI API key required for OpenAI embeddings")
            
            print(f"Using OpenAI embeddings ({Config.OPENAI_EMBEDDING_MODEL})...")
            try:
                from src.embeddings.multilingual_embeddings import MultilingualOpenAIEmbeddings
                
                self.embedding = MultilingualOpenAIEmbeddings(
                    model_name=Config.OPENAI_EMBEDDING_MODEL
                )
            except Exception as e:
                print(f"Failed to load multilingual OpenAI wrapper: {e}")
                print("Falling back to standard OpenAI embeddings...")
                self.embedding = OpenAIEmbeddings(model=Config.OPENAI_EMBEDDING_MODEL)
        
        self.vectorstore = None
        self.retriever = None
        self.parent_store = None  # For parent document retrieval
        self.hybrid_retriever = None  # For hybrid search
        self._use_parent_retrieval = False
        self._use_hybrid_search = False
        self._use_reranker = False
    
    def create_vectorstore(self, documents: List[Document]):
        """
        Create vector store from documents (legacy simple chunking).
        
        Args:
            documents: List of documents to embed (should be pre-chunked)
        """
        if not documents:
            print("No documents to embed.")
            return
            
        self.vectorstore = FAISS.from_documents(documents, self.embedding)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 10}
        )
        self._use_parent_retrieval = False
        self._use_hybrid_search = False
    
    def create_parent_document_vectorstore(
        self, 
        documents: List[Document], 
        table_documents: List[Document] = None,
        use_hybrid: bool = None
    ):
        """
        Create vector store with Parent Document Retrieval (Small-to-Big strategy).
        
        This method:
        1. Splits documents into large parent chunks (~2000 tokens)
        2. Further splits parents into small child chunks (~400 tokens)
        3. Indexes child chunks for search, stores parent chunks for retrieval
        4. Optionally adds BM25 hybrid search for keyword matching
        5. Handles table documents specially (no chunking, summary for embedding)
        6. Returns parent chunks when children match
        
        Args:
            documents: List of raw text documents (NOT pre-chunked)
            table_documents: List of table Document objects (summary as content, Markdown in metadata)
            use_hybrid: Enable hybrid search (BM25 + Dense). Defaults to config setting.
        """
        if not documents and not table_documents:
            print("No documents to process for parent document retrieval.")
            return
        
        from src.config.config import Config
        from src.document_ingestion.parent_document_retriever import create_parent_document_retriever
        
        # Determine if hybrid search should be used
        if use_hybrid is None:
            use_hybrid = Config.HYBRID_SEARCH_ENABLED
        
        print("Creating Parent Document Retriever...")
        self.parent_store, base_retriever = create_parent_document_retriever(
            documents=documents if documents else [],
            embedding_model=self.embedding,
            k=5
        )
        
        # Add table documents if provided
        if table_documents:
            self.parent_store.add_table_documents(table_documents)
        
        # Get the vectorstore from the parent store
        self.vectorstore = self.parent_store.vectorstore
        self._use_parent_retrieval = True
        
        if use_hybrid and self.parent_store.child_chunks:
            # Create hybrid retriever with BM25
            from src.retriever.hybrid_retriever import create_hybrid_retriever
            
            print("Enabling Hybrid Search (BM25 + Dense)...")
            
            # Initialize re-ranker if enabled
            reranker = None
            if Config.RERANKER_ENABLED:
                from src.retriever.reranker import CrossEncoderReranker
                print("Loading Cross-Encoder re-ranker...")
                reranker = CrossEncoderReranker(Config.RERANKER_MODEL)
                self._use_reranker = reranker.is_available()
            else:
                self._use_reranker = False
            
            self.hybrid_retriever = create_hybrid_retriever(
                child_documents=self.parent_store.child_chunks,
                parent_store=self.parent_store.parent_store,
                dense_vectorstore=self.vectorstore,
                reranker=reranker,
                k=Config.FINAL_TOP_K,
                use_reranker=self._use_reranker
            )
            self.retriever = self.hybrid_retriever
            self._use_hybrid_search = True
            print("Hybrid Search enabled successfully.")
        else:
            self.retriever = base_retriever
            self._use_hybrid_search = False
            self._use_reranker = False
            print("Using dense-only retrieval (hybrid disabled).")
        
        print("Parent Document Retriever created successfully.")
    
    def get_retriever(self):
        """
        Get the retriever instance.
        
        Returns:
            Retriever instance (HybridRetriever, ParentDocumentRetriever, or standard FAISS retriever)
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or create_parent_document_vectorstore first.")
        return self.retriever
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents (parent chunks if using parent retrieval)
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or create_parent_document_vectorstore first.")
        
        # Use the retriever directly - it handles parent mapping internally
        return self.retriever.invoke(query)
    
    def is_using_parent_retrieval(self) -> bool:
        """Check if using parent document retrieval strategy."""
        return self._use_parent_retrieval
    
    def is_using_hybrid_search(self) -> bool:
        """Check if using hybrid search (BM25 + Dense)."""
        return self._use_hybrid_search
    
    def is_using_reranker(self) -> bool:
        """Check if using cross-encoder re-ranking."""
        return self._use_reranker
