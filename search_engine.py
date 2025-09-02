"""Main search engine API and orchestration."""
import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from models import (
    SearchQuery, SearchResponse, SearchResult, HealthStatus, 
    IndexStats, CrawledPage, ProcessingState
)
from crawler import WebCrawler
from normalizer import HTMLNormalizer
from chunker import SemanticChunker
from embedder import EmbeddingGenerator, AsyncEmbeddingGenerator
from vector_store import VectorStore
from config import config

logger = logging.getLogger(__name__)


class SearchEngine:
    """Main search engine class that orchestrates all components."""
    
    def __init__(self):
        """Initialize search engine components."""
        self.embedding_generator = EmbeddingGenerator()
        self.async_embedder = AsyncEmbeddingGenerator(self.embedding_generator)
        self.normalizer = HTMLNormalizer()
        self.chunker = SemanticChunker()
        self.vector_store: Optional[VectorStore] = None
        self.initialized = False
    
    async def initialize(self) -> None:
        """Initialize all components asynchronously."""
        logger.info("Initializing search engine...")
        
        try:
            # Load embedding model
            await self.async_embedder.load_model()
            
            # Initialize vector store with correct dimension
            embedding_dim = self.embedding_generator.get_embedding_dimension()
            self.vector_store = VectorStore(dimension=embedding_dim)
            self.vector_store.initialize()
            
            # Try to load existing index
            try:
                self.vector_store.load(config.HNSW_INDEX_PATH)
                logger.info("Loaded existing vector index")
            except FileNotFoundError:
                logger.info("No existing index found, will build from scratch")
            
            self.initialized = True
            logger.info("Search engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize search engine: {e}")
            raise
    
    async def crawl_and_index_urls(self, urls: List[str], max_pages: int = 100) -> Dict[str, Any]:
        """Crawl URLs and add them to the search index."""
        if not self.initialized:
            raise RuntimeError("Search engine not initialized")
        
        start_time = time.time()
        stats = {
            'pages_crawled': 0,
            'pages_processed': 0,
            'chunks_created': 0,
            'embeddings_generated': 0,
            'errors': []
        }
        
        try:
            # Crawl pages
            logger.info(f"Starting crawl of {len(urls)} URLs (max {max_pages} pages)")
            async with WebCrawler() as crawler:
                crawled_pages = await crawler.crawl_urls(urls, max_pages=max_pages)
            
            stats['pages_crawled'] = len(crawled_pages)
            
            if not crawled_pages:
                logger.warning("No pages were crawled")
                return stats
            
            # Process pages in batches
            batch_size = 10
            for i in range(0, len(crawled_pages), batch_size):
                batch = crawled_pages[i:i + batch_size]
                await self._process_page_batch(batch, stats)
            
            # Save updated index
            if stats['embeddings_generated'] > 0:
                self.vector_store.save(config.HNSW_INDEX_PATH)
                logger.info("Saved updated vector index")
            
            total_time = time.time() - start_time
            stats['total_time_seconds'] = total_time
            
            logger.info(f"Indexing completed in {total_time:.2f} seconds")
            logger.info(f"Stats: {stats}")
            
            return stats
            
        except Exception as e:
            logger.error(f"Error during crawling and indexing: {e}")
            stats['errors'].append(str(e))
            return stats
    
    async def _process_page_batch(self, pages: List[CrawledPage], stats: Dict[str, Any]) -> None:
        """Process a batch of pages."""
        all_chunks = []
        
        for page in pages:
            try:
                # Normalize HTML content
                normalized_content = self.normalizer.normalize_page(page)
                
                # Chunk the content
                chunks = self.chunker.chunk_content(normalized_content)
                
                # Update page metadata in chunks (simplified - would use proper page store)
                for chunk in chunks:
                    chunk.page_id = page.id
                
                all_chunks.extend(chunks)
                stats['pages_processed'] += 1
                stats['chunks_created'] += len(chunks)
                
            except Exception as e:
                logger.error(f"Error processing page {page.url}: {e}")
                stats['errors'].append(f"Page {page.url}: {str(e)}")
        
        # Generate embeddings for all chunks in batch
        if all_chunks:
            try:
                embeddings = await self.async_embedder.generate_embeddings_batch(
                    all_chunks, normalize=True
                )
                
                # Add to vector store
                self.vector_store.add_chunks_with_embeddings(all_chunks, embeddings)
                
                stats['embeddings_generated'] += len(embeddings)
                logger.info(f"Processed batch: {len(all_chunks)} chunks, {len(embeddings)} embeddings")
                
            except Exception as e:
                logger.error(f"Error generating embeddings for batch: {e}")
                stats['errors'].append(f"Embeddings: {str(e)}")
    
    async def search(self, query: SearchQuery) -> SearchResponse:
        """Perform semantic search."""
        if not self.initialized or not self.vector_store:
            raise RuntimeError("Search engine not initialized")
        
        start_time = time.time()
        
        try:
            # Generate query embedding
            embedding_start = time.time()
            query_embedding = await self.async_embedder.generate_embedding_single(query.query)
            embedding_time = (time.time() - embedding_start) * 1000
            
            # Perform vector search
            search_start = time.time()
            results = self.vector_store.search(
                query_embedding, 
                top_k=min(query.top_k, config.MAX_TOP_K),
                filters=query.filters
            )
            search_time = (time.time() - search_start) * 1000
            
            # Enhance results with page metadata (simplified)
            enhanced_results = await self._enhance_search_results(results, query.query)
            
            total_time = (time.time() - start_time) * 1000
            
            return SearchResponse(
                query=query.query,
                results=enhanced_results,
                total_results=len(enhanced_results),
                search_time_ms=total_time,
                query_embedding_time_ms=embedding_time,
                vector_search_time_ms=search_time
            )
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
    async def _enhance_search_results(self, results: List[SearchResult], query: str) -> List[SearchResult]:
        """Enhance search results with additional metadata and snippets."""
        # In a full implementation, this would:
        # 1. Look up page metadata (title, URL) from a page store
        # 2. Generate better snippets highlighting query matches
        # 3. Apply additional ranking factors
        # 4. Deduplicate results from the same page
        
        enhanced = []
        seen_pages = set()
        
        for result in results:
            # Simple deduplication by page
            if result.page_id in seen_pages:
                continue
            seen_pages.add(result.page_id)
            
            # Mock page metadata (would come from actual page store)
            result.url = f"https://example.com/page/{result.page_id}"
            result.title = f"Document {result.page_id}"
            
            # Improve snippet (simplified)
            if len(result.snippet) > 200:
                result.snippet = result.snippet[:197] + "..."
            
            enhanced.append(result)
        
        return enhanced
    
    def get_health_status(self) -> HealthStatus:
        """Get system health status."""
        try:
            index_stats = None
            if self.vector_store:
                store_stats = self.vector_store.get_stats()
                index_stats = IndexStats(
                    total_documents=store_stats.get('total_chunks', 0),
                    total_chunks=store_stats.get('total_chunks', 0),
                    total_embeddings=store_stats.get('hnsw_index', {}).get('total_elements', 0),
                    index_size_mb=0.0,  # Would calculate actual size
                    last_updated=None  # Would track actual update time
                )
            
            return HealthStatus(
                status="healthy" if self.initialized else "initializing",
                database_connected=True,  # Would check actual DB
                redis_connected=True,    # Would check actual Redis
                index_loaded=self.vector_store is not None,
                embedding_model_loaded=self.embedding_generator.model_loaded,
                index_stats=index_stats
            )
            
        except Exception as e:
            logger.error(f"Error getting health status: {e}")
            return HealthStatus(
                status="unhealthy",
                database_connected=False,
                redis_connected=False,
                index_loaded=False,
                embedding_model_loaded=False
            )


# Global search engine instance
search_engine = SearchEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    logger.info("Starting search engine...")
    await search_engine.initialize()
    yield
    # Shutdown
    logger.info("Shutting down search engine...")


# FastAPI application
app = FastAPI(
    title="Embedding Search Engine",
    description="Neural embedding-based web search engine",
    version="1.0.0",
    lifespan=lifespan
)


# API Endpoints
@app.get("/health")
async def health_check() -> HealthStatus:
    """Health check endpoint."""
    return search_engine.get_health_status()


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(query: SearchQuery) -> SearchResponse:
    """Search endpoint."""
    if not query.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    return await search_engine.search(query)


@app.get("/search")
async def search_get_endpoint(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(default=10, description="Number of results to return")
) -> SearchResponse:
    """GET version of search endpoint for easier testing."""
    query = SearchQuery(query=q, top_k=top_k)
    return await search_engine.search(query)


class CrawlRequest(BaseModel):
    """Request to crawl and index URLs."""
    urls: List[str]
    max_pages: int = 100


@app.post("/crawl")
async def crawl_endpoint(request: CrawlRequest) -> Dict[str, Any]:
    """Crawl and index URLs."""
    if not request.urls:
        raise HTTPException(status_code=400, detail="URLs cannot be empty")
    
    # Validate URLs
    invalid_urls = [url for url in request.urls if not url.startswith(('http://', 'https://'))]
    if invalid_urls:
        raise HTTPException(status_code=400, detail=f"Invalid URLs: {invalid_urls}")
    
    result = await search_engine.crawl_and_index_urls(request.urls, request.max_pages)
    return {"status": "completed", "stats": result}


@app.get("/stats")
async def stats_endpoint() -> Dict[str, Any]:
    """Get search engine statistics."""
    health = search_engine.get_health_status()
    return {
        "status": health.status,
        "index_stats": health.index_stats.dict() if health.index_stats else None,
        "model_loaded": health.embedding_model_loaded
    }


if __name__ == "__main__":
    import uvicorn
    
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    uvicorn.run(
        "search_engine:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
        log_level=config.LOG_LEVEL.lower()
    )