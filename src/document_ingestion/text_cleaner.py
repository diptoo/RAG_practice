"""Text cleaning and normalization module for Bangla and English text"""

import re
import unicodedata

class TextCleaner:
    """Handles text cleaning and normalization"""
    
    @staticmethod
    def normalize_bangla(text: str) -> str:
        """
        Normalize Bangla text using unicode normalization and custom rules
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
            
        # Normalize unicode characters to NFC (Canonical Decomposition, followed by Canonical Composition)
        text = unicodedata.normalize('NFC', text)
        
        # Common Bangla fixes
        
        # Fix broken chandrabindu
        text = text.replace('\u0981', 'ঁ')
        
        # Fix broken nukta
        text = text.replace('\u09bc', '়')
        
        # Fix broken hasant
        text = text.replace('\u09cd', '্')
        
        # Remove zero width joiner/non-joiner if they cause issues (optional, keeping for now)
        # text = text.replace('\u200c', '') # ZWNJ
        # text = text.replace('\u200d', '') # ZWJ
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    @staticmethod
    def clean_text(text: str) -> str:
        """
        General text cleaning
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
            
        # Normalize unicode
        text = unicodedata.normalize('NFC', text)
        
        # Remove non-printable characters but keep newlines for structure if needed
        # For RAG, we usually want to keep sentence structure
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    @staticmethod
    def is_bangla(text: str) -> bool:
        """
        Detect if text contains Bangla characters
        
        Args:
            text: Input text
            
        Returns:
            True if Bangla characters found
        """
        # Bangla unicode range: U+0980 to U+09FF
        for char in text:
            if '\u0980' <= char <= '\u09ff':
                return True
        return False
