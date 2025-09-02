"""Example usage of the search engine components."""
import asyncio
import logging
from typing import List

from search_engine import SearchEngine
from models import SearchQuery


async def example_crawl_and_search():
    """Example of crawling content and performing searches."""
    print("🔍 Embedding Search Engine - Example Usage")
    print("=" * 50)
    
    # Initialize search engine
    search_engine = SearchEngine()
    await search_engine.initialize()
    
    print("✅ Search engine initialized")
    
    # Example URLs to crawl - using educational content
    urls_to_crawl = [
        "https://docs.python.org/3/tutorial/introduction.html",
        "https://docs.python.org/3/tutorial/controlflow.html",
        "https://docs.python.org/3/tutorial/datastructures.html",
        "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
    ]
    
    print(f"🕸️ Starting to crawl {len(urls_to_crawl)} URLs...")
    
    # Crawl and index content
    try:
        stats = await search_engine.crawl_and_index_urls(urls_to_crawl, max_pages=10)
        print(f"📊 Crawling completed!")
        print(f"   - Pages crawled: {stats['pages_crawled']}")
        print(f"   - Pages processed: {stats['pages_processed']}")
        print(f"   - Chunks created: {stats['chunks_created']}")
        print(f"   - Embeddings generated: {stats['embeddings_generated']}")
        if stats['errors']:
            print(f"   - Errors: {len(stats['errors'])}")
    except Exception as e:
        print(f"❌ Crawling failed: {e}")
        return
    
    # Example search queries
    example_queries = [
        "how to define a function in Python",
        "what are Python data types",
        "how to create a REST API",
        "handling HTTP requests",
        "Python list operations",
        "conditional statements in Python"
    ]
    
    print(f"\n🔍 Testing search with {len(example_queries)} queries...")
    
    for query_text in example_queries:
        print(f"\n📋 Query: '{query_text}'")
        try:
            query = SearchQuery(query=query_text, top_k=3)
            response = await search_engine.search(query)
            
            print(f"   ⏱️  Search time: {response.search_time_ms:.0f}ms")
            print(f"   📄 Results: {len(response.results)}")
            
            for i, result in enumerate(response.results[:3], 1):
                print(f"   {i}. Score: {result.score:.3f}")
                print(f"      Snippet: {result.snippet[:80]}...")
                
        except Exception as e:
            print(f"   ❌ Search failed: {e}")
    
    print("\n✅ Example completed!")


async def example_direct_components():
    """Example of using individual components directly."""
    print("\n🔧 Testing Individual Components")
    print("=" * 40)
    
    # Test embedding generation
    from embedder import EmbeddingGenerator, AsyncEmbeddingGenerator
    from models import TextChunk
    import hashlib
    
    print("🧠 Testing embedding generation...")
    
    try:
        # Create test chunks
        test_chunks = [
            TextChunk(
                id=hashlib.sha256("test1".encode()).hexdigest(),
                page_id="test_page",
                content="This is a test about machine learning algorithms.",
                context="Introduction. This is a test about machine learning algorithms.",
                chunk_index=0,
                start_position=0,
                end_position=50,
                semantic_type="paragraph"
            ),
            TextChunk(
                id=hashlib.sha256("test2".encode()).hexdigest(),
                page_id="test_page",
                content="Python is a versatile programming language.",
                context="Programming Languages. Python is a versatile programming language.",
                chunk_index=1,
                start_position=51,
                end_position=100,
                semantic_type="paragraph"
            )
        ]
        
        embedder = EmbeddingGenerator()
        async_embedder = AsyncEmbeddingGenerator(embedder)
        
        await async_embedder.load_model()
        print("   ✅ Embedding model loaded")
        
        embeddings = await async_embedder.generate_embeddings_batch(test_chunks)
        print(f"   ✅ Generated {len(embeddings)} embeddings")
        print(f"   📏 Embedding dimension: {len(embeddings[0].embedding)}")
        
        # Test similarity
        similarity = embedder.compute_similarity(
            embeddings[0].embedding,
            embeddings[1].embedding
        )
        print(f"   📊 Similarity between test chunks: {similarity:.4f}")
        
    except Exception as e:
        print(f"   ❌ Embedding test failed: {e}")
        print("   Note: This requires sentence-transformers to be installed")
    
    # Test HTML normalization
    print("\n📄 Testing HTML normalization...")
    
    try:
        from normalizer import HTMLNormalizer
        from models import CrawledPage, ProcessingState
        from datetime import datetime
        
        # Test HTML content
        test_html = """
        <!DOCTYPE html>
        <html>
        <head><title>Test Page</title></head>
        <body>
            <nav>Navigation</nav>
            <main>
                <h1>Main Title</h1>
                <p>This is the main content with <strong>important</strong> information.</p>
                <ul>
                    <li>First item</li>
                    <li>Second item</li>
                </ul>
            </main>
            <footer>Footer content</footer>
            <script>console.log('test');</script>
        </body>
        </html>
        """
        
        page = CrawledPage(
            id="test_page",
            url="https://example.com/test",
            title="Test Page",
            content="",
            html=test_html,
            status_code=200,
            headers={},
            crawl_timestamp=datetime.utcnow(),
            processing_state=ProcessingState.CRAWLING
        )
        
        normalizer = HTMLNormalizer()
        normalized = normalizer.normalize_page(page)
        
        print("   ✅ HTML normalized successfully")
        print(f"   📝 Content length: {len(normalized.main_content)} characters")
        print(f"   🏗️  Semantic elements: {len(normalized.semantic_elements)}")
        
    except Exception as e:
        print(f"   ❌ HTML normalization test failed: {e}")
    
    print("\n✅ Component tests completed!")


async def main():
    """Run all examples."""
    logging.basicConfig(level=logging.INFO)
    
    print("🚀 Starting Search Engine Examples\n")
    
    try:
        # Run main example
        await example_crawl_and_search()
        
        # Run component tests
        await example_direct_components()
        
        print("\n🎉 All examples completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python main.py' to start the web interface")
        print("2. Visit http://localhost:8000 to try the search interface")
        print("3. Use the /crawl API to add more content")
        
    except KeyboardInterrupt:
        print("\n⏹️  Examples stopped by user")
    except Exception as e:
        print(f"\n❌ Example failed: {e}")
        logging.error(f"Example error: {e}", exc_info=True)


if __name__ == "__main__":
    asyncio.run(main())