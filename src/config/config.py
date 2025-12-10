"""Configuration module for Agentic RAG system"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for RAG system"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Model Configuration
    LLM_MODEL = "openai:gpt-4o"
    
    # Embedding Model Configuration
    USE_LOCAL_EMBEDDINGS = True                              # Use local HuggingFace model
    LOCAL_EMBEDDING_MODEL = "intfloat/multilingual-e5-large" # Multilingual E5 for Bangla+English
    OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"        # OpenAI alternative
    EMBEDDING_DEVICE = None                                  # Auto-detect (CUDA if available)
    
    # Document Processing - Simple Chunking (legacy)
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Parent Document Retrieval Configuration
    PARENT_CHUNK_SIZE = 2000      # Large chunks for context preservation
    CHILD_CHUNK_SIZE = 400        # Small chunks for precise search
    PARENT_CHUNK_OVERLAP = 200    # Overlap for parent chunks
    CHILD_CHUNK_OVERLAP = 100     # Overlap for child chunks
    
    # Hybrid Search Configuration
    HYBRID_SEARCH_ENABLED = True   # Enable hybrid search (BM25 + Dense)
    DENSE_WEIGHT = 0.4             # Weight for dense vector search (semantic)
    SPARSE_WEIGHT = 0.6            # Weight for BM25 sparse search (keyword)
    BM25_K1 = 1.5                  # BM25 term frequency saturation parameter
    BM25_B = 0.75                  # BM25 document length normalization
    
    # MMR Retrieval Configuration (for source diversity)
    MMR_FETCH_K = 20               # Initial candidates to consider for MMR
    MMR_LAMBDA_MULT = 0.5          # Balance: 0=max diversity, 1=max similarity
    MIN_UNIQUE_SOURCES = 2         # Ensure chunks from at least N sources if available
    
    # Re-ranking Configuration
    RERANKER_ENABLED = True                      # Enable cross-encoder re-ranking
    RERANKER_MODEL = "BAAI/bge-reranker-base"   # Cross-encoder model for re-ranking
    INITIAL_RETRIEVAL_K = 50                     # Candidates to retrieve before re-ranking
    FINAL_TOP_K = 5                              # Final results after re-ranking
    
    # Table Parsing Configuration
    TABLE_PARSING_ENABLED = True                 # Enable specialized table extraction
    TABLE_SUMMARY_GENERATION = True              # Generate LLM summaries for tables
    # Keep tables intact (no chunking) - tables are embedded by summary, returned as Markdown
    
    # Subject Injection Configuration
    SUBJECT_INJECTION_ENABLED = True             # Extract subject from first page, inject into all chunks
    
    # Query Decomposition Configuration
    QUERY_DECOMPOSITION_ENABLED = True           # Enable query decomposition for complex queries
    MAX_DOCS_PER_SUBQUERY = 3                    # Max documents to retrieve per sub-question
    # Complex queries are auto-detected and split into sub-questions
    
    # Default URLs
    DEFAULT_URLS = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/"
    ]
    
    @classmethod
    def get_llm(cls):
        """Initialize and return the LLM model"""
        os.environ["OPENAI_API_KEY"] = cls.OPENAI_API_KEY
        return init_chat_model(cls.LLM_MODEL)