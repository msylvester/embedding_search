"""Data models for the search engine."""
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


class ProcessingState(str, Enum):
    """States for document processing pipeline."""
    QUEUED = "queued"
    CRAWLING = "crawling"
    NORMALIZING = "normalizing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"


class CrawlRequest(BaseModel):
    """Request to crawl a URL."""
    url: str = Field(..., description="URL to crawl")
    depth: int = Field(default=0, description="Current crawl depth")
    max_depth: int = Field(default=3, description="Maximum crawl depth")


class CrawledPage(BaseModel):
    """Represents a crawled web page."""
    id: Optional[str] = None
    url: str
    title: Optional[str] = None
    content: str
    html: str
    status_code: int
    headers: Dict[str, str] = Field(default_factory=dict)
    crawl_timestamp: datetime = Field(default_factory=datetime.utcnow)
    processing_state: ProcessingState = ProcessingState.QUEUED
    error_message: Optional[str] = None


class NormalizedContent(BaseModel):
    """Normalized and cleaned content from a web page."""
    page_id: str
    title: str
    main_content: str
    semantic_elements: List[Dict[str, Any]] = Field(default_factory=list)
    meta_data: Dict[str, Any] = Field(default_factory=dict)
    links: List[str] = Field(default_factory=list)


class TextChunk(BaseModel):
    """A chunk of text with context for embedding."""
    id: Optional[str] = None
    page_id: str
    content: str
    context: str  # Includes headings, surrounding text, etc.
    chunk_index: int
    start_position: int
    end_position: int
    semantic_type: str = "paragraph"  # paragraph, table, list, etc.


class DocumentEmbedding(BaseModel):
    """Embedding vector for a text chunk."""
    chunk_id: str
    embedding: List[float]
    model_name: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SearchQuery(BaseModel):
    """Search query request."""
    query: str = Field(..., description="Search query text")
    top_k: int = Field(default=10, description="Number of results to return")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Optional filters")


class SearchResult(BaseModel):
    """Individual search result."""
    page_id: str
    chunk_id: str
    url: str
    title: str
    snippet: str
    context: str
    score: float
    rank: int


class SearchResponse(BaseModel):
    """Response containing search results."""
    query: str
    results: List[SearchResult]
    total_results: int
    search_time_ms: float
    query_embedding_time_ms: float
    vector_search_time_ms: float


class IndexStats(BaseModel):
    """Statistics about the search index."""
    total_documents: int
    total_chunks: int
    total_embeddings: int
    index_size_mb: float
    last_updated: datetime


class HealthStatus(BaseModel):
    """System health status."""
    status: str
    database_connected: bool
    redis_connected: bool
    index_loaded: bool
    embedding_model_loaded: bool
    index_stats: Optional[IndexStats] = None