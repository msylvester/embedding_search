# Embedding Search Engine

A neural embedding-based web search engine inspired by Wilson Lin's search engine project. This implementation provides semantic search capabilities using sentence transformers and HNSW for fast approximate nearest neighbor search.

## Features

- 🧠 **Semantic Search**: Understanding query intent, not just keywords
- 🚀 **Fast Search**: Millisecond response times with HNSW indexing  
- 🕸️ **Web Crawling**: Respectful web crawler with robots.txt compliance
- 📄 **Content Processing**: HTML normalization and semantic chunking
- 🎯 **Context Preservation**: Maintains document structure and context
- 🌐 **Web Interface**: Clean, responsive search interface
- 📊 **API Access**: RESTful API for programmatic access

## Architecture

The system consists of several key components:

1. **Web Crawler** (`crawler.py`): Fetches web pages with rate limiting and politeness
2. **HTML Normalizer** (`normalizer.py`): Cleans and extracts semantic content
3. **Text Chunker** (`chunker.py`): Segments text while preserving context
4. **Embedding Generator** (`embedder.py`): Creates vector embeddings using sentence transformers
5. **Vector Store** (`vector_store.py`): HNSW-based similarity search index
6. **Search Engine** (`search_engine.py`): Main orchestration and API
7. **Web Interface** (`web_interface.py`): User-friendly web frontend

## Installation

### Prerequisites

- Python 3.8 or higher
- At least 4GB of RAM (8GB+ recommended)
- 2GB of disk space for models and data

### Setup

1. Clone or download the project:
```bash
git clone <repository-url>
cd embeddings
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the spaCy model for text processing:
```bash
python -m spacy download en_core_web_sm
```

4. (Optional) Configure settings by setting environment variables:
```bash
export EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
export API_PORT=8000
export DATA_DIR="./data"
```

## Usage

### Starting the Search Engine

Run the main application:
```bash
python main.py
```

This will start both the web interface and API server. By default:
- Web interface: http://localhost:8000
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Adding Content

Before searching, you need to crawl and index some content. You can do this via the API:

```bash
curl -X POST "http://localhost:8000/crawl" \
     -H "Content-Type: application/json" \
     -d '{
       "urls": ["https://docs.python.org/3/", "https://fastapi.tiangolo.com/"],
       "max_pages": 50
     }'
```

Or use the Python API directly:
```python
import asyncio
from search_engine import search_engine

async def index_content():
    await search_engine.initialize()
    stats = await search_engine.crawl_and_index_urls([
        "https://docs.python.org/3/tutorial/",
        "https://fastapi.tiangolo.com/tutorial/"
    ], max_pages=20)
    print(f"Indexed {stats['embeddings_generated']} chunks")

asyncio.run(index_content())
```

### Searching

#### Web Interface
Visit http://localhost:8000 and enter your search query. The interface supports natural language queries like:
- "How to install Python packages"
- "What is the difference between async and sync"
- "Best practices for API design"

#### API
```bash
curl -X POST "http://localhost:8000/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "how to handle errors in Python", "top_k": 10}'
```

Or using the GET endpoint:
```bash
curl "http://localhost:8000/search?q=error%20handling&top_k=10"
```

## Configuration

The system can be configured via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | Server host |
| `API_PORT` | `8000` | Server port |
| `EMBEDDING_MODEL` | `sentence-transformers/multi-qa-mpnet-base-dot-v1` | Sentence transformer model |
| `DATA_DIR` | `./data` | Data directory |
| `HNSW_INDEX_PATH` | `./data/hnsw_index.bin` | Vector index file |
| `MAX_CRAWL_DEPTH` | `3` | Maximum crawl depth |
| `CRAWL_DELAY` | `1.0` | Delay between requests (seconds) |
| `CHUNK_SIZE` | `512` | Maximum chunk size |
| `DEFAULT_TOP_K` | `10` | Default number of results |

## Project Structure

```
embeddings/
├── main.py                 # Application entry point
├── config.py               # Configuration settings
├── models.py               # Data models
├── crawler.py              # Web crawler
├── normalizer.py           # HTML normalization
├── chunker.py              # Text chunking
├── embedder.py             # Embedding generation
├── vector_store.py         # Vector storage and search
├── search_engine.py        # Main search engine API
├── web_interface.py        # Web interface
├── requirements.txt        # Python dependencies
├── templates/
│   └── search.html         # Web interface template
├── static/
│   └── style.css           # CSS styles
└── data/                   # Data directory (created automatically)
    ├── index/              # Vector indices
    └── logs/               # Application logs
```

## API Endpoints

- `GET /` - Web interface
- `POST /search` - Semantic search
- `GET /search` - Search with query parameters
- `POST /crawl` - Crawl and index URLs
- `GET /health` - System health check
- `GET /stats` - Index statistics
- `GET /docs` - API documentation

## Performance Notes

- **First Run**: The first time you start the system, it will download the embedding model (~400MB)
- **Memory Usage**: Expect ~2-4GB RAM usage depending on model and index size
- **Search Speed**: Typical search latency is 50-500ms depending on index size
- **Indexing Speed**: Can process ~10-50 pages per minute depending on content complexity

## Limitations

This is a proof-of-concept implementation with some limitations:

- **Scale**: Designed for thousands to tens of thousands of documents, not billions
- **Storage**: Uses in-memory indices; for large scale would need distributed storage
- **Crawling**: Basic crawler without sophisticated duplicate detection or content quality filtering
- **Ranking**: Simple similarity-based ranking without additional signals like PageRank

## Example Queries

The system works best with natural language queries:

- ✅ "How do I handle exceptions in Python?"
- ✅ "What's the difference between GET and POST requests?"
- ✅ "Best practices for database optimization"
- ✅ "How to deploy a FastAPI application"

Rather than keyword-based queries:
- ❌ "python exception handling"  
- ❌ "GET POST difference"

## Troubleshooting

### Model Download Issues
If you see errors about missing models, ensure you have internet connectivity and try:
```bash
# For spaCy
python -m spacy download en_core_web_sm

# For sentence-transformers (downloads automatically on first use)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### Memory Issues
If you encounter out-of-memory errors:
- Reduce `CHUNK_SIZE` and batch sizes
- Use a smaller embedding model like `all-MiniLM-L6-v2`
- Process fewer pages at once

### Search Returns No Results
- Check that you've indexed content using the `/crawl` endpoint
- Verify the search index was created in the data directory
- Check the logs for indexing errors

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Areas for improvement:

- Better content quality filtering
- More sophisticated ranking algorithms
- Distributed storage and search
- Additional content sources (PDFs, etc.)
- Enhanced web interface features

## Credits

Inspired by Wilson Lin's blog post on building a search engine from scratch. This implementation adapts and simplifies the concepts for educational and experimental use.