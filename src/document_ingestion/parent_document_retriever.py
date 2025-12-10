"""Parent Document Retrieval module for improved context preservation.

This module implements the Small-to-Big retrieval strategy:
1. Documents are split into large "Parent" chunks (~2000 tokens) for context
2. Parents are split into smaller "Child" chunks (~400 tokens) for precise search
3. Child chunks are indexed with parent_id in metadata
4. When retrieving, we search children but return parent chunks to the LLM

Note: This is a custom implementation compatible with LangChain 1.x
"""

from typing import List, Dict, Optional, Any
import uuid
import os

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from pydantic import Field

from src.config.config import Config


class ParentDocumentStore:
    """Manages parent document storage and child indexing.
    
    This class implements a custom Small-to-Big retrieval strategy:
    - Child chunks are indexed in FAISS for precise semantic search
    - Parent chunks are stored in a dictionary for context preservation
    - Retrieved results return the full parent chunk for better LLM context
    """
    
    def __init__(self, embedding_model):
        """
        Initialize the Parent Document Store.
        
        Args:
            embedding_model: The embedding model to use for vectorization
        """
        self.embedding = embedding_model
        self.vectorstore = None
        
        # Parent document store (parent_id -> Document)
        self.parent_store: Dict[str, Document] = {}
        
        # Child chunks stored for BM25 hybrid search
        self.child_chunks: List[Document] = []
        
        # Bangla-aware separators (includes '।' for Bangla full stop)
        self.separators = ["\n\n", "।", "\n", " ", ""]
        
        # Parent splitter - large chunks for context
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.PARENT_CHUNK_SIZE,
            chunk_overlap=Config.PARENT_CHUNK_OVERLAP,
            separators=self.separators
        )
        
        # Child splitter - small chunks for precise search
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHILD_CHUNK_SIZE,
            chunk_overlap=Config.CHILD_CHUNK_OVERLAP,
            separators=self.separators
        )
    
    def _create_parent_and_child_chunks(
        self, 
        documents: List[Document]
    ) -> tuple[List[Document], List[Document]]:
        """
        Create parent and child chunks from documents.
        
        Args:
            documents: List of raw documents
            
        Returns:
            Tuple of (parent_chunks, child_chunks)
        """
        parent_chunks = []
        child_chunks = []
        
        for doc in documents:
            # First, create parent chunks from the document
            parents = self.parent_splitter.split_documents([doc])
            
            for parent in parents:
                # Generate unique ID for this parent
                parent_id = str(uuid.uuid4())
                
                # Store parent with its ID
                parent.metadata["parent_id"] = parent_id
                parent.metadata["chunk_type"] = "parent"
                parent_chunks.append(parent)
                
                # Store parent in the parent store
                self.parent_store[parent_id] = parent
                
                # Create child chunks from this parent
                children = self.child_splitter.split_documents([parent])
                
                for child in children:
                    # Link child to parent via parent_id
                    child.metadata["parent_id"] = parent_id
                    child.metadata["chunk_type"] = "child"
                    child_chunks.append(child)
        
        return parent_chunks, child_chunks
    
    def initialize_vectorstore(self, documents: List[Document]) -> None:
        """
        Initialize the vector store with documents using parent document retrieval.
        
        This method:
        1. Splits documents into parent chunks
        2. Splits parents into child chunks
        3. Indexes child chunks in FAISS
        4. Stores parent chunks for retrieval
        
        Args:
            documents: List of raw documents to process
        """
        if not documents:
            print("No documents to process for parent document retrieval.")
            return
        
        print(f"Initializing Parent Document Retriever with {len(documents)} documents...")
        print(f"  Parent chunk size: {Config.PARENT_CHUNK_SIZE}")
        print(f"  Child chunk size: {Config.CHILD_CHUNK_SIZE}")
        
        # Create parent and child chunks
        parent_chunks, child_chunks = self._create_parent_and_child_chunks(documents)
        
        # Store child chunks for BM25 hybrid search
        self.child_chunks = child_chunks
        
        print(f"  Created {len(parent_chunks)} parent chunks")
        print(f"  Created {len(child_chunks)} child chunks for indexing")
        
        if not child_chunks:
            print("Warning: No child chunks created. Check document sizes.")
            return
        
        # Create FAISS vectorstore from child chunks
        self.vectorstore = FAISS.from_documents(child_chunks, self.embedding)
        
        print(f"  Indexed {len(child_chunks)} child chunks in FAISS")
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieve relevant parent documents for a query using MMR.
        
        This performs MMR search on child chunks for diversity,
        then returns the corresponding parent chunks for better context.
        Also ensures source diversity (chunks from multiple PDF sources).
        
        Args:
            query: Search query
            k: Number of parent documents to retrieve
            
        Returns:
            List of parent documents (with full context, from diverse sources)
        """
        if self.vectorstore is None:
            raise ValueError("Retriever not initialized. Call initialize_vectorstore first.")
        
        # Use MMR for diversity: find more candidates, select diverse subset
        child_results = self.vectorstore.max_marginal_relevance_search(
            query, 
            k=k * 3,  # Get more children to account for parent deduplication
            fetch_k=Config.MMR_FETCH_K,
            lambda_mult=Config.MMR_LAMBDA_MULT
        )
        
        # Get unique parent IDs from child results with source diversity
        seen_parent_ids = set()
        seen_sources = set()
        parent_docs = []
        deferred_docs = []  # Docs from already-seen sources, used if diversity quota not met
        
        for child in child_results:
            parent_id = child.metadata.get("parent_id")
            source = child.metadata.get("source", "unknown")
            
            if parent_id and parent_id not in seen_parent_ids:
                seen_parent_ids.add(parent_id)
                parent_doc = self.parent_store.get(parent_id)
                
                if parent_doc:
                    # Prioritize docs from new sources for diversity
                    if source not in seen_sources:
                        seen_sources.add(source)
                        parent_docs.append(parent_doc)
                    else:
                        deferred_docs.append(parent_doc)
                    
                    if len(parent_docs) >= k:
                        break
        
        # If we haven't met k results, add deferred docs
        while len(parent_docs) < k and deferred_docs:
            parent_docs.append(deferred_docs.pop(0))
        
        # Log diversity stats
        if parent_docs:
            final_sources = set(d.metadata.get("source", "unknown") for d in parent_docs)
            print(f"  Retrieved {len(parent_docs)} docs from {len(final_sources)} unique sources")
        
        return parent_docs
    
    def get_stats(self) -> Dict[str, int]:
        """Get statistics about the store."""
        table_count = len([d for d in self.parent_store.values() 
                          if d.metadata.get("content_type") == "table"])
        return {
            "num_parent_chunks": len(self.parent_store),
            "num_child_chunks": len(self.vectorstore.docstore._dict) if self.vectorstore else 0,
            "num_tables": table_count
        }
    
    def add_table_documents(self, table_docs: List[Document]) -> None:
        """
        Add table documents to the store.
        
        Tables are special:
        - page_content = summary (for embedding/search)
        - metadata.markdown_table = full table (for LLM context)
        - Not chunked further
        
        Args:
            table_docs: List of table Document objects
        """
        if not table_docs:
            return
        
        print(f"  Adding {len(table_docs)} table documents...")
        
        for table_doc in table_docs:
            # Use existing table_id or generate one
            table_id = table_doc.metadata.get("table_id", str(uuid.uuid4()))
            
            # Create a "parent" document that stores the full Markdown table
            # The page_content is the summary for search
            parent_doc = Document(
                page_content=table_doc.metadata.get("markdown_table", table_doc.page_content),
                metadata={
                    **table_doc.metadata,
                    "parent_id": table_id,
                    "chunk_type": "table_parent",
                    "content_type": "table"
                }
            )
            self.parent_store[table_id] = parent_doc
            
            # Create a "child" document with summary for indexing
            child_doc = Document(
                page_content=table_doc.page_content,  # Summary
                metadata={
                    **table_doc.metadata,
                    "parent_id": table_id,
                    "chunk_type": "table_child",
                    "content_type": "table"
                }
            )
            self.child_chunks.append(child_doc)
        
        # Re-index if vectorstore exists
        if self.vectorstore is not None and table_docs:
            # Add new documents to existing vectorstore
            self.vectorstore.add_documents(
                [doc for doc in self.child_chunks 
                 if doc.metadata.get("content_type") == "table"]
            )
            print(f"  Indexed {len(table_docs)} table summaries")


class CustomParentDocumentRetriever(BaseRetriever):
    """A custom retriever that returns parent documents based on child chunk search.
    
    This retriever wraps the ParentDocumentStore to provide a LangChain-compatible
    retriever interface.
    """
    
    parent_store: ParentDocumentStore = Field(exclude=True)
    k: int = Field(default=5)
    
    class Config:
        arbitrary_types_allowed = True
    
    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """Retrieve parent documents based on child chunk similarity search."""
        return self.parent_store.retrieve(query, k=self.k)
    
    async def _aget_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """Async version - falls back to sync."""
        return self._get_relevant_documents(query, **kwargs)


def create_parent_document_retriever(
    documents: List[Document],
    embedding_model,
    k: int = 5
) -> tuple[ParentDocumentStore, CustomParentDocumentRetriever]:
    """
    Factory function to create a ParentDocumentStore with initialized retriever.
    
    Args:
        documents: List of raw documents to process
        embedding_model: The embedding model to use
        k: Number of documents to retrieve
        
    Returns:
        Tuple of (ParentDocumentStore, CustomParentDocumentRetriever)
    """
    store = ParentDocumentStore(embedding_model)
    store.initialize_vectorstore(documents)
    
    retriever = CustomParentDocumentRetriever(parent_store=store, k=k)
    
    return store, retriever
