"""Multilingual Embedding module for bilingual (Bangla/English) RAG.

This module provides optimized embeddings for bilingual finance applications:
1. Uses intfloat/multilingual-e5-large for HuggingFace (or text-embedding-3-large for OpenAI)
2. Implements E5-specific prefix formatting:
   - "query: " for user questions
   - "passage: " for document chunks
3. Normalizes Bangla text (Unicode normalization, zero-width characters)
4. Supports GPU (CUDA) when available
"""

import os
import re
import unicodedata
from typing import List, Optional, Literal, Union
from enum import Enum

import torch
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from src.config.config import Config


class EmbeddingType(Enum):
    """Type of text being embedded."""
    QUERY = "query"      # User questions
    DOCUMENT = "doc"     # Document chunks/passages


class BanglaTextNormalizer:
    """Normalizes Bangla text for consistent embeddings.
    
    Handles:
    - Unicode NFC normalization
    - Zero-width characters (ZWJ, ZWNJ, ZWS)
    - Bangla-specific diacritics
    - Mixed Bangla-English text
    """
    
    # Zero-width characters that can cause embedding inconsistencies
    ZERO_WIDTH_CHARS = [
        '\u200b',  # Zero Width Space (ZWS)
        '\u200c',  # Zero Width Non-Joiner (ZWNJ)
        '\u200d',  # Zero Width Joiner (ZWJ)
        '\u200e',  # Left-to-Right Mark
        '\u200f',  # Right-to-Left Mark
        '\ufeff',  # Byte Order Mark (BOM)
    ]
    
    # Bangla Unicode range
    BANGLA_RANGE = (0x0980, 0x09FF)
    
    @classmethod
    def normalize(cls, text: str) -> str:
        """
        Normalize text for embedding.
        
        Steps:
        1. Unicode NFC normalization
        2. Remove zero-width characters
        3. Normalize whitespace
        4. Strip edges
        
        Args:
            text: Input text (Bangla, English, or mixed)
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        # Step 1: Unicode NFC normalization
        text = unicodedata.normalize('NFC', text)
        
        # Step 2: Remove zero-width characters
        for char in cls.ZERO_WIDTH_CHARS:
            text = text.replace(char, '')
        
        # Step 3: Normalize whitespace (multiple spaces to single)
        text = re.sub(r'\s+', ' ', text)
        
        # Step 4: Strip edges
        text = text.strip()
        
        return text
    
    @classmethod
    def is_bangla(cls, text: str) -> bool:
        """Check if text contains Bangla characters."""
        for char in text:
            if cls.BANGLA_RANGE[0] <= ord(char) <= cls.BANGLA_RANGE[1]:
                return True
        return False
    
    @classmethod
    def normalize_for_embedding(cls, text: str, text_type: EmbeddingType) -> str:
        """
        Normalize text and add E5 prefix.
        
        Args:
            text: Input text
            text_type: Whether this is a query or document
            
        Returns:
            Normalized text with appropriate prefix
        """
        # Normalize text
        normalized = cls.normalize(text)
        
        # Add E5 prefix
        if text_type == EmbeddingType.QUERY:
            return f"query: {normalized}"
        else:
            return f"passage: {normalized}"


class MultilingualE5Embeddings(Embeddings):
    """Multilingual E5 embeddings using SentenceTransformers.
    
    Features:
    - Uses intfloat/multilingual-e5-large model
    - Automatic E5 prefix handling
    - GPU/CUDA support when available
    - Bangla text normalization
    """
    
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        batch_size: int = 32
    ):
        """
        Initialize the multilingual embeddings.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ('cuda', 'cpu', or None for auto)
            normalize_embeddings: Whether to L2-normalize embeddings
            batch_size: Batch size for encoding
        """
        from sentence_transformers import SentenceTransformer
        
        # Auto-detect device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.normalizer = BanglaTextNormalizer()
        
        print(f"Loading multilingual embeddings: {model_name}")
        print(f"  Device: {device}")
        
        self.model = SentenceTransformer(model_name, device=device)
        
        print(f"  Model loaded successfully")
        print(f"  Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def _prepare_texts(
        self, 
        texts: List[str], 
        text_type: EmbeddingType
    ) -> List[str]:
        """Prepare texts with normalization and E5 prefixes."""
        prepared = []
        for text in texts:
            # Normalize and add prefix
            prepared_text = self.normalizer.normalize_for_embedding(text, text_type)
            prepared.append(prepared_text)
        return prepared
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed document chunks with "passage: " prefix.
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embeddings
        """
        if not texts:
            return []
        
        # Prepare with passage prefix
        prepared = self._prepare_texts(texts, EmbeddingType.DOCUMENT)
        
        # Encode
        embeddings = self.model.encode(
            prepared,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=len(texts) > 50
        )
        
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a query with "query: " prefix.
        
        Args:
            text: Query text
            
        Returns:
            Query embedding
        """
        # Prepare with query prefix
        prepared = self.normalizer.normalize_for_embedding(text, EmbeddingType.QUERY)
        
        # Encode
        embedding = self.model.encode(
            prepared,
            normalize_embeddings=self.normalize_embeddings
        )
        
        return embedding.tolist()


class MultilingualOpenAIEmbeddings(Embeddings):
    """OpenAI embeddings with text-embedding-3-large for multilingual support.
    
    Features:
    - Uses text-embedding-3-large model
    - Bangla text normalization
    - No special prefix needed for OpenAI
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        dimensions: Optional[int] = None
    ):
        """
        Initialize OpenAI embeddings.
        
        Args:
            model_name: OpenAI model name
            dimensions: Optional dimension reduction (e.g., 1024 for faster search)
        """
        from langchain_openai import OpenAIEmbeddings
        
        self.model_name = model_name
        self.dimensions = dimensions
        self.normalizer = BanglaTextNormalizer()
        
        print(f"Loading OpenAI embeddings: {model_name}")
        
        # Initialize OpenAI embeddings
        kwargs = {"model": model_name}
        if dimensions:
            kwargs["dimensions"] = dimensions
            print(f"  Dimension reduction: {dimensions}")
        
        self._embeddings = OpenAIEmbeddings(**kwargs)
        print(f"  Model loaded successfully")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document chunks."""
        if not texts:
            return []
        
        # Normalize Bangla text
        normalized = [self.normalizer.normalize(t) for t in texts]
        
        return self._embeddings.embed_documents(normalized)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query."""
        # Normalize Bangla text
        normalized = self.normalizer.normalize(text)
        
        return self._embeddings.embed_query(normalized)


def get_embedding(
    text: Union[str, List[str]], 
    text_type: Literal['doc', 'query'] = 'doc',
    model: Optional[Embeddings] = None,
    use_local: bool = True
) -> Union[List[float], List[List[float]]]:
    """
    Helper function to get embeddings with automatic prefix handling.
    
    Args:
        text: Single text or list of texts to embed
        text_type: 'doc' for documents, 'query' for user questions
        model: Pre-initialized embedding model (uses default if None)
        use_local: Use local HuggingFace model (True) or OpenAI (False)
        
    Returns:
        Embedding(s) as list(s) of floats
    
    Example:
        # Embed a query
        query_embedding = get_embedding("What is the interest rate?", type='query')
        
        # Embed documents
        doc_embeddings = get_embedding(["Document 1...", "Document 2..."], type='doc')
    """
    # Initialize model if not provided
    if model is None:
        model = create_multilingual_embeddings(use_local=use_local)
    
    # Handle single text vs list
    is_single = isinstance(text, str)
    texts = [text] if is_single else text
    
    # Get embeddings based on type
    if text_type == 'query':
        if is_single:
            return model.embed_query(texts[0])
        else:
            # For multiple queries, embed each individually
            return [model.embed_query(t) for t in texts]
    else:
        embeddings = model.embed_documents(texts)
        return embeddings[0] if is_single else embeddings


def create_multilingual_embeddings(
    use_local: bool = True,
    model_name: Optional[str] = None,
    device: Optional[str] = None
) -> Embeddings:
    """
    Create a multilingual embedding model.
    
    Args:
        use_local: Use local HuggingFace model (True) or OpenAI (False)
        model_name: Override default model name
        device: Device for local model ('cuda', 'cpu', or None for auto)
        
    Returns:
        Configured Embeddings instance
    """
    if use_local:
        # Use multilingual E5
        model_name = model_name or "intfloat/multilingual-e5-large"
        return MultilingualE5Embeddings(
            model_name=model_name,
            device=device
        )
    else:
        # Use OpenAI text-embedding-3-large
        model_name = model_name or "text-embedding-3-large"
        return MultilingualOpenAIEmbeddings(model_name=model_name)


# Convenience functions for backward compatibility
def embed_query(text: str, model: Optional[Embeddings] = None) -> List[float]:
    """Embed a query with proper prefix."""
    return get_embedding(text, text_type='query', model=model)


def embed_documents(texts: List[str], model: Optional[Embeddings] = None) -> List[List[float]]:
    """Embed documents with proper prefix."""
    return get_embedding(texts, text_type='doc', model=model)
