"""Main application entry point with web interface."""
import logging
import asyncio
from pathlib import Path

from search_engine import app
from web_interface import create_web_app
from config import config


def setup_data_directories():
    """Create necessary data directories."""
    data_dir = Path(config.DATA_DIR)
    data_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    (data_dir / "index").mkdir(exist_ok=True)
    (data_dir / "logs").mkdir(exist_ok=True)


def setup_logging():
    """Configure logging."""
    log_level = getattr(logging, config.LOG_LEVEL.upper())
    
    # Create logs directory
    log_dir = Path(config.DATA_DIR) / "logs"
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "search_engine.log")
        ]
    )
    
    # Reduce noise from some libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def main():
    """Main application entry point."""
    print("🔍 Embedding Search Engine")
    print("=" * 50)
    
    # Setup
    setup_data_directories()
    setup_logging()
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Embedding Search Engine")
    
    try:
        # Create the web-enabled app
        web_app = create_web_app(app)
        
        print(f"🌐 Web interface: http://{config.API_HOST}:{config.API_PORT}")
        print(f"📚 API docs: http://{config.API_HOST}:{config.API_PORT}/docs")
        print(f"❤️  Health check: http://{config.API_HOST}:{config.API_PORT}/health")
        print()
        print("Example usage:")
        print("1. Visit the web interface to search")
        print("2. Use the /crawl endpoint to add content")
        print("3. Use the /search API endpoint for programmatic access")
        print()
        
        # Start the server
        import uvicorn
        config_obj = uvicorn.Config(
            app=web_app,
            host=config.API_HOST,
            port=config.API_PORT,
            log_level=config.LOG_LEVEL.lower(),
            reload=False  # Set to True for development
        )
        server = uvicorn.Server(config_obj)
        await server.serve()
        
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Application error: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())