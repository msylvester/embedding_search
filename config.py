"""Configuration settings for the search engine."""
import os
from typing import Optional


class Config:
    # API Settings
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    
    # Database Settings
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/search_engine")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    
    # Embedding Model Settings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/multi-qa-mpnet-base-dot-v1")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    MAX_SEQUENCE_LENGTH: int = int(os.getenv("MAX_SEQUENCE_LENGTH", "512"))
    
    # Vector Index Settings
    HNSW_INDEX_PATH: str = os.getenv("HNSW_INDEX_PATH", "./data/hnsw_index.bin")
    HNSW_M: int = int(os.getenv("HNSW_M", "16"))
    HNSW_EF_CONSTRUCTION: int = int(os.getenv("HNSW_EF_CONSTRUCTION", "200"))
    HNSW_EF: int = int(os.getenv("HNSW_EF", "50"))
    
    # Crawler Settings
    MAX_CRAWL_DEPTH: int = int(os.getenv("MAX_CRAWL_DEPTH", "3"))
    CRAWL_DELAY: float = float(os.getenv("CRAWL_DELAY", "1.0"))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))
    USER_AGENT: str = os.getenv("USER_AGENT", "EmbeddingSearchBot/1.0")
    
    # Processing Settings
    MAX_PAGE_SIZE: int = int(os.getenv("MAX_PAGE_SIZE", "10485760"))  # 10MB
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    
    # Search Settings
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "10"))
    MAX_TOP_K: int = int(os.getenv("MAX_TOP_K", "100"))
    
    # Storage Settings
    DATA_DIR: str = os.getenv("DATA_DIR", "./data")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


config = Config()