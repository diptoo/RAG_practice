"""Hybrid Retriever module combining BM25 sparse search with dense vector search.

This module implements:
1. BanglaAwareTokenizer - UTF-8 tokenizer for Bangla and English text
2. BM25Retriever - Sparse retriever using rank_bm25
3. HybridRetriever - Ensemble combining BM25 + dense with weighted scoring
"""

from typing import List, Dict, Optional, Tuple, Any
import re
import unicodedata
from collections import defaultdict

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from rank_bm25 import BM25Okapi

from src.config.config import Config


class BanglaAwareTokenizer:
    """Tokenizer that properly handles Bangla (UTF-8) and English text.
    
    Features:
    - Unicode normalization (NFC)
    - Bangla-aware word boundary detection
    - Preserves Bangla conjuncts (যুক্তবর্ণ)
    - Handles mixed Bangla-English text
    - Lowercases English for matching
    """
    
    # Bangla Unicode range: U+0980 to U+09FF
    BANGLA_PATTERN = re.compile(r'[\u0980-\u09FF]+')
    # English alphanumeric pattern
    ENGLISH_PATTERN = re.compile(r'[a-zA-Z0-9]+')
    # Common financial acronyms to preserve
    ACRONYMS = {'brpd', 'sme', 'npl', 'lcl', 'msme', 'cib', 'nid', 'tin', 'bin', 'etin'}
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words, handling Bangla and English.
        
        Args:
            text: Input text (can be mixed Bangla/English)
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        # Normalize Unicode to NFC (canonical composition)
        text = unicodedata.normalize('NFC', text)
        
        tokens = []
        
        # Find all Bangla words
        bangla_matches = self.BANGLA_PATTERN.findall(text)
        tokens.extend(bangla_matches)
        
        # Find all English/alphanumeric words
        english_matches = self.ENGLISH_PATTERN.findall(text)
        for word in english_matches:
            lower_word = word.lower()
            tokens.append(lower_word)
        
        return tokens
    
    def tokenize_for_search(self, text: str) -> List[str]:
        """
        Tokenize query text, keeping original tokens for better matching.
        
        Args:
            text: Query text
            
        Returns:
            List of tokens optimized for search
        """
        tokens = self.tokenize(text)
        
        # For search, also add uppercase versions of potential acronyms
        enhanced_tokens = []
        for token in tokens:
            enhanced_tokens.append(token)
            # If it looks like an acronym, also add uppercase
            if token.lower() in self.ACRONYMS or (token.isupper() and len(token) <= 5):
                enhanced_tokens.append(token.upper())
        
        return enhanced_tokens


class BM25Retriever:
    """BM25-based sparse retriever for keyword matching.
    
    Uses rank_bm25 library with Bangla-aware tokenization.
    """
    
    def __init__(
        self,
        documents: List[Document],
        tokenizer: Optional[BanglaAwareTokenizer] = None,
        k1: float = 1.5,
        b: float = 0.75
    ):
        """
        Initialize BM25 retriever.
        
        Args:
            documents: List of documents to index
            tokenizer: Tokenizer to use (defaults to BanglaAwareTokenizer)
            k1: BM25 term frequency saturation parameter
            b: BM25 document length normalization
        """
        self.tokenizer = tokenizer or BanglaAwareTokenizer()
        self.documents = documents
        self.k1 = k1
        self.b = b
        
        # Tokenize all documents
        self.tokenized_corpus = [
            self.tokenizer.tokenize(doc.page_content) 
            for doc in documents
        ]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=k1,
            b=b
        )
    
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """
        Retrieve documents matching the query.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of (document, score) tuples sorted by score descending
        """
        # Tokenize query
        query_tokens = self.tokenizer.tokenize_for_search(query)
        
        if not query_tokens:
            return []
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        scored_docs = [
            (self.documents[i], scores[i]) 
            for i in range(len(scores))
            if scores[i] > 0  # Only include matches
        ]
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs[:k]
    
    def get_scores(self, query: str) -> List[float]:
        """Get raw BM25 scores for all documents."""
        query_tokens = self.tokenizer.tokenize_for_search(query)
        if not query_tokens:
            return [0.0] * len(self.documents)
        return list(self.bm25.get_scores(query_tokens))


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining BM25 sparse search with dense vector search.
    
    Uses weighted scoring with Reciprocal Rank Fusion (RRF) to merge results.
    """
    
    # Dense retriever (FAISS-based)
    dense_retriever: Any = Field(exclude=True)
    # BM25 retriever
    bm25_retriever: BM25Retriever = Field(exclude=True)
    # Parent document store for mapping child -> parent
    parent_store: Dict[str, Document] = Field(exclude=True)
    # All child documents indexed
    child_documents: List[Document] = Field(exclude=True)
    # Optional re-ranker for improving relevance
    reranker: Any = Field(default=None, exclude=True)
    
    # Configuration
    k: int = Field(default=5)
    initial_k: int = Field(default=50)  # Candidates before re-ranking
    final_k: int = Field(default=5)      # Results after re-ranking
    dense_weight: float = Field(default=0.5)
    sparse_weight: float = Field(default=0.5)
    use_reranker: bool = Field(default=True)
    
    class Config:
        arbitrary_types_allowed = True
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range using min-max normalization."""
        if not scores or all(s == 0 for s in scores):
            return [0.0] * len(scores)
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [(s - min_score) / (max_score - min_score) for s in scores]
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
        k_constant: int = 60
    ) -> List[Tuple[Document, float]]:
        """
        Combine results using Reciprocal Rank Fusion.
        
        RRF Score = sum(1 / (k + rank)) for each list
        
        Args:
            dense_results: (document, score) from dense retriever
            sparse_results: (document, score) from BM25 retriever
            k_constant: Smoothing constant (default 60)
            
        Returns:
            Combined results sorted by RRF score
        """
        scores = defaultdict(float)
        doc_map = {}
        
        # Process dense results
        for rank, (doc, _) in enumerate(dense_results):
            doc_id = doc.metadata.get("parent_id", id(doc))
            scores[doc_id] += self.dense_weight * (1.0 / (k_constant + rank + 1))
            doc_map[doc_id] = doc
        
        # Process sparse results
        for rank, (doc, _) in enumerate(sparse_results):
            doc_id = doc.metadata.get("parent_id", id(doc))
            scores[doc_id] += self.sparse_weight * (1.0 / (k_constant + rank + 1))
            doc_map[doc_id] = doc
        
        # Sort by combined score
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return [(doc_map[doc_id], score) for doc_id, score in sorted_results]
    
    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """
        Retrieve documents using hybrid search with optional re-ranking.
        
        Pipeline:
        1. Retrieve initial_k candidates via BM25 + Dense fusion
        2. Re-rank with Cross-Encoder (if enabled)
        3. Map child chunks to parent chunks
        4. Return final_k results
        """
        # Use initial_k for retrieval, final_k for output
        retrieve_k = self.initial_k if self.reranker and self.use_reranker else self.k
        output_k = self.final_k if self.reranker and self.use_reranker else self.k
        
        # Get dense results using MMR for diversity
        try:
            dense_docs = self.dense_retriever.max_marginal_relevance_search(
                query, 
                k=retrieve_k,
                fetch_k=Config.MMR_FETCH_K,
                lambda_mult=Config.MMR_LAMBDA_MULT
            )
            dense_results = [(doc, 1.0 - (i * 0.01)) for i, doc in enumerate(dense_docs)]
        except Exception as e:
            print(f"Dense search error: {e}")
            dense_results = []
        
        # Get BM25 results
        try:
            sparse_results = self.bm25_retriever.retrieve(query, k=retrieve_k)
        except Exception as e:
            print(f"BM25 search error: {e}")
            sparse_results = []
        
        # Combine results
        if not dense_results and not sparse_results:
            return []
        if not dense_results:
            child_docs = [doc for doc, _ in sparse_results[:retrieve_k]]
        elif not sparse_results:
            child_docs = [doc for doc, _ in dense_results[:retrieve_k]]
        else:
            # Combine using RRF
            combined = self._reciprocal_rank_fusion(dense_results, sparse_results)
            child_docs = [doc for doc, _ in combined[:retrieve_k]]
        
        # Re-rank if enabled
        if self.reranker and self.use_reranker and child_docs:
            try:
                child_docs = self.reranker.rerank(query, child_docs, top_k=output_k * 2)
            except Exception as e:
                print(f"Re-ranking error: {e}")
                # Continue with un-reranked results
        
        # Map child chunks to parent chunks with source diversity
        seen_parent_ids = set()
        seen_sources = set()
        parent_docs = []
        deferred_docs = []  # Docs from already-seen sources
        
        for child in child_docs:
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
                    
                    if len(parent_docs) >= output_k:
                        break
        
        # Fill remaining slots with deferred docs if needed
        while len(parent_docs) < output_k and deferred_docs:
            parent_docs.append(deferred_docs.pop(0))
        
        return parent_docs
    
    async def _aget_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """Async version - falls back to sync."""
        return self._get_relevant_documents(query, **kwargs)


def create_hybrid_retriever(
    child_documents: List[Document],
    parent_store: Dict[str, Document],
    dense_vectorstore,
    reranker = None,
    k: int = 5,
    initial_k: Optional[int] = None,
    final_k: Optional[int] = None,
    dense_weight: Optional[float] = None,
    sparse_weight: Optional[float] = None,
    use_reranker: bool = True
) -> HybridRetriever:
    """
    Factory function to create a HybridRetriever with optional re-ranking.
    
    Args:
        child_documents: List of child chunks for BM25 indexing
        parent_store: Dictionary mapping parent_id -> parent Document
        dense_vectorstore: FAISS vectorstore for dense search
        reranker: Optional CrossEncoderReranker for re-ranking
        k: Number of documents to retrieve (used if no re-ranking)
        initial_k: Candidates to retrieve before re-ranking. Defaults to config.
        final_k: Results after re-ranking. Defaults to config.
        dense_weight: Weight for dense search (default from config)
        sparse_weight: Weight for sparse search (default from config)
        use_reranker: Whether to use re-ranker if available
        
    Returns:
        Configured HybridRetriever
    """
    # Use config defaults if not specified
    dense_weight = dense_weight if dense_weight is not None else Config.DENSE_WEIGHT
    sparse_weight = sparse_weight if sparse_weight is not None else Config.SPARSE_WEIGHT
    initial_k = initial_k if initial_k is not None else Config.INITIAL_RETRIEVAL_K
    final_k = final_k if final_k is not None else Config.FINAL_TOP_K
    
    # Create BM25 retriever
    tokenizer = BanglaAwareTokenizer()
    bm25_retriever = BM25Retriever(
        documents=child_documents,
        tokenizer=tokenizer,
        k1=Config.BM25_K1,
        b=Config.BM25_B
    )
    
    print(f"  Created BM25 index with {len(child_documents)} documents")
    print(f"  Weights: dense={dense_weight}, sparse={sparse_weight}")
    
    if reranker and use_reranker:
        print(f"  Re-ranking enabled: initial_k={initial_k}, final_k={final_k}")
    
    return HybridRetriever(
        dense_retriever=dense_vectorstore,
        bm25_retriever=bm25_retriever,
        parent_store=parent_store,
        child_documents=child_documents,
        reranker=reranker,
        k=k,
        initial_k=initial_k,
        final_k=final_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        use_reranker=use_reranker
    )
