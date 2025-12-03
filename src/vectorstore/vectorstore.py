"""Vector store module for document embedding and retrieval"""

from typing import List
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

class VectorStore:
    """Manages vector store operations"""
    
    def __init__(self, use_local: bool = False):
        """
        Initialize vector store
        
        Args:
            use_local: If True, use local HuggingFace embeddings. 
                       If False, try OpenAI (requires key).
        """
        # Check if OpenAI API key is available
        api_key = os.getenv("OPENAI_API_KEY")
        
        if use_local or not api_key:
            print("Using local multilingual embeddings (paraphrase-multilingual-mpnet-base-v2)...")
            try:
                # Using a multilingual model that works well for many languages including Bangla
                self.embedding = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
                )
            except Exception as e:
                print(f"Failed to load local embeddings: {e}")
                if api_key:
                    print("Falling back to OpenAI embeddings...")
                    self.embedding = OpenAIEmbeddings(model="text-embedding-3-large")
                else:
                    raise ValueError("Local embeddings failed and no OpenAI API key found.")
        else:
            print("Using OpenAI embeddings (text-embedding-3-large)...")
            self.embedding = OpenAIEmbeddings(model="text-embedding-3-large")
        
        self.vectorstore = None
        self.retriever = None
    
    def create_vectorstore(self, documents: List[Document]):
        """
        Create vector store from documents
        
        Args:
            documents: List of documents to embed
        """
        if not documents:
            print("No documents to embed.")
            return
            
        self.vectorstore = FAISS.from_documents(documents, self.embedding)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 10}
        )
    
    def get_retriever(self):
        """
        Get the retriever instance
        
        Returns:
            Retriever instance
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever.invoke(query)