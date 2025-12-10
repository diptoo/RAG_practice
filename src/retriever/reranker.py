"""Cross-Encoder Re-ranker module for improving retrieval quality.

This module implements a re-ranking step using Cross-Encoder models:
1. Takes initial retrieval candidates (e.g., 50 documents)
2. Scores each document against the query using Cross-Encoder
3. Returns top-k documents sorted by relevance score

Cross-Encoders are more accurate than Bi-Encoders because they process
query-document pairs together, capturing deeper semantic relationships.
"""

from typing import List, Tuple, Optional
import time

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.config.config import Config


class CrossEncoderReranker:
    """Re-ranks documents using a Cross-Encoder model.
    
    Cross-Encoders process (query, document) pairs together and output
    a relevance score. This is slower than Bi-Encoders but more accurate.
    
    Recommended for re-ranking a small set of candidates (e.g., 50 docs).
    """
    
    _instance = None  # Singleton instance for model caching
    
    def __new__(cls, model_name: Optional[str] = None):
        """Singleton pattern to avoid loading model multiple times."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the Cross-Encoder re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model to use.
                        Defaults to Config.RERANKER_MODEL.
        """
        if self._initialized:
            return
            
        self.model_name = model_name or Config.RERANKER_MODEL
        print(f"Loading Cross-Encoder re-ranker: {self.model_name}...")
        
        try:
            self.model = CrossEncoder(self.model_name)
            print(f"  Re-ranker loaded successfully.")
            self._initialized = True
        except Exception as e:
            print(f"  Failed to load re-ranker: {e}")
            self.model = None
            self._initialized = False
    
    def is_available(self) -> bool:
        """Check if the re-ranker model is loaded and available."""
        return self.model is not None
    
    def score_pairs(
        self, 
        query: str, 
        documents: List[Document]
    ) -> List[Tuple[Document, float]]:
        """
        Score all query-document pairs.
        
        Args:
            query: The search query
            documents: List of documents to score
            
        Returns:
            List of (document, score) tuples
        """
        if not self.is_available():
            # Return documents with default scores if model unavailable
            return [(doc, 0.0) for doc in documents]
        
        if not documents:
            return []
        
        # Create query-document pairs for scoring
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get relevance scores from cross-encoder
        scores = self.model.predict(pairs)
        
        # Combine documents with their scores
        return list(zip(documents, scores))
    
    def rerank(
        self, 
        query: str, 
        documents: List[Document], 
        top_k: Optional[int] = None,
        return_scores: bool = False
    ) -> List[Document]:
        """
        Re-rank documents by relevance to the query.
        
        Args:
            query: The search query
            documents: List of documents to re-rank
            top_k: Number of top documents to return. Defaults to Config.FINAL_TOP_K.
            return_scores: If True, return (document, score) tuples
            
        Returns:
            List of re-ranked documents (or document-score tuples if return_scores=True)
        """
        if top_k is None:
            top_k = Config.FINAL_TOP_K
        
        if not documents:
            return []
        
        if not self.is_available():
            print("Warning: Re-ranker not available. Returning original order.")
            return documents[:top_k]
        
        start_time = time.time()
        
        # Score all documents
        scored_docs = self.score_pairs(query, documents)
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        elapsed = time.time() - start_time
        print(f"  Re-ranked {len(documents)} docs in {elapsed:.2f}s")
        
        # Return top-k
        if return_scores:
            return scored_docs[:top_k]
        else:
            return [doc for doc, _ in scored_docs[:top_k]]
    
    def rerank_with_threshold(
        self, 
        query: str, 
        documents: List[Document], 
        threshold: float = 0.0,
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Re-rank documents and filter by minimum relevance threshold.
        
        Args:
            query: The search query
            documents: List of documents to re-rank
            threshold: Minimum relevance score to include
            top_k: Maximum number of documents to return
            
        Returns:
            List of re-ranked documents above the threshold
        """
        scored_docs = self.rerank(query, documents, top_k=len(documents), return_scores=True)
        
        # Filter by threshold
        filtered = [(doc, score) for doc, score in scored_docs if score >= threshold]
        
        if top_k:
            filtered = filtered[:top_k]
        
        return [doc for doc, _ in filtered]


class RerankerPipeline:
    """Combines initial retrieval with re-ranking in a single pipeline.
    
    This class wraps the retrieval and re-ranking steps together.
    """
    
    def __init__(
        self, 
        retriever,
        reranker: Optional[CrossEncoderReranker] = None,
        initial_k: Optional[int] = None,
        final_k: Optional[int] = None
    ):
        """
        Initialize the re-ranking pipeline.
        
        Args:
            retriever: The base retriever (e.g., HybridRetriever)
            reranker: CrossEncoderReranker instance. Created if None and enabled.
            initial_k: Number of candidates to retrieve. Defaults to config.
            final_k: Number of results after re-ranking. Defaults to config.
        """
        self.retriever = retriever
        self.initial_k = initial_k or Config.INITIAL_RETRIEVAL_K
        self.final_k = final_k or Config.FINAL_TOP_K
        
        # Initialize re-ranker if enabled
        if Config.RERANKER_ENABLED:
            self.reranker = reranker or CrossEncoderReranker()
        else:
            self.reranker = None
    
    def retrieve_and_rerank(self, query: str) -> List[Document]:
        """
        Retrieve candidates and re-rank them.
        
        Args:
            query: The search query
            
        Returns:
            List of top-k re-ranked documents
        """
        # Step 1: Retrieve initial candidates
        print(f"Retrieving top {self.initial_k} candidates...")
        candidates = self.retriever.invoke(query)
        
        # Limit to initial_k (retriever might return fewer)
        candidates = candidates[:self.initial_k]
        print(f"  Got {len(candidates)} candidates")
        
        # Step 2: Re-rank if enabled
        if self.reranker and self.reranker.is_available():
            print(f"Re-ranking to top {self.final_k}...")
            results = self.reranker.rerank(query, candidates, top_k=self.final_k)
        else:
            results = candidates[:self.final_k]
        
        return results


def get_reranker() -> Optional[CrossEncoderReranker]:
    """
    Get the singleton re-ranker instance.
    
    Returns:
        CrossEncoderReranker if enabled, None otherwise.
    """
    if Config.RERANKER_ENABLED:
        return CrossEncoderReranker()
    return None
