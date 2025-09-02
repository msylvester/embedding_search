"""Web interface for the search engine using FastAPI and Jinja2."""
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, Query, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, RedirectResponse

from models import SearchQuery
from search_engine import search_engine

logger = logging.getLogger(__name__)

# Setup templates and static files
templates = Jinja2Templates(directory="templates")


def create_web_app(main_app: FastAPI) -> FastAPI:
    """Add web interface routes to the main FastAPI app."""
    
    # Mount static files
    static_path = Path("static")
    if static_path.exists():
        main_app.mount("/static", StaticFiles(directory="static"), name="static")
    
    @main_app.get("/", response_class=HTMLResponse)
    async def home(
        request: Request,
        q: Optional[str] = Query(None, description="Search query"),
        top_k: int = Query(10, description="Number of results")
    ):
        """Home page and search results."""
        context = {
            "request": request,
            "query": q,
            "top_k": top_k,
            "results": [],
            "total_results": 0,
            "search_time_ms": 0,
            "query_embedding_time_ms": 0,
            "vector_search_time_ms": 0
        }
        
        # If there's a search query, perform the search
        if q and q.strip():
            try:
                search_query = SearchQuery(query=q.strip(), top_k=min(top_k, 50))
                search_response = await search_engine.search(search_query)
                
                context.update({
                    "results": search_response.results,
                    "total_results": search_response.total_results,
                    "search_time_ms": search_response.search_time_ms,
                    "query_embedding_time_ms": search_response.query_embedding_time_ms,
                    "vector_search_time_ms": search_response.vector_search_time_ms
                })
                
            except Exception as e:
                logger.error(f"Search error: {e}")
                context["error"] = f"Search failed: {str(e)}"
        
        return templates.TemplateResponse("search.html", context)
    
    @main_app.post("/", response_class=HTMLResponse)
    async def search_post(
        request: Request,
        q: str = Form(..., description="Search query"),
        top_k: int = Form(10, description="Number of results")
    ):
        """Handle POST search form submission."""
        if not q.strip():
            return RedirectResponse(url="/", status_code=302)
        
        # Redirect to GET with query parameters for better UX
        return RedirectResponse(url=f"/?q={q}&top_k={top_k}", status_code=302)
    
    @main_app.get("/about", response_class=HTMLResponse)
    async def about(request: Request):
        """About page."""
        context = {
            "request": request,
            "title": "About Embedding Search"
        }
        
        # For now, redirect to home - could create dedicated about template
        return RedirectResponse(url="/", status_code=302)
    
    return main_app


# Health check template for web interface
@search_engine.app.get("/health/web", response_class=HTMLResponse)
async def health_web(request: Request):
    """Web version of health check."""
    try:
        health_status = search_engine.get_health_status()
        
        context = {
            "request": request,
            "health": health_status,
            "title": "System Health"
        }
        
        # Simple HTML response
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>System Health</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .status {{ padding: 10px; border-radius: 5px; margin: 10px 0; }}
                .healthy {{ background-color: #d4edda; color: #155724; }}
                .unhealthy {{ background-color: #f8d7da; color: #721c24; }}
                .info {{ background-color: #d1ecf1; color: #0c5460; }}
            </style>
        </head>
        <body>
            <h1>System Health Status</h1>
            
            <div class="status {'healthy' if health_status.status == 'healthy' else 'unhealthy'}">
                <strong>Overall Status:</strong> {health_status.status}
            </div>
            
            <div class="info">
                <h3>Component Status:</h3>
                <ul>
                    <li>Database Connected: {'✅' if health_status.database_connected else '❌'}</li>
                    <li>Redis Connected: {'✅' if health_status.redis_connected else '❌'}</li>
                    <li>Index Loaded: {'✅' if health_status.index_loaded else '❌'}</li>
                    <li>Embedding Model Loaded: {'✅' if health_status.embedding_model_loaded else '❌'}</li>
                </ul>
            </div>
            
            {f'''
            <div class="info">
                <h3>Index Statistics:</h3>
                <ul>
                    <li>Total Documents: {health_status.index_stats.total_documents}</li>
                    <li>Total Chunks: {health_status.index_stats.total_chunks}</li>
                    <li>Total Embeddings: {health_status.index_stats.total_embeddings}</li>
                    <li>Index Size: {health_status.index_stats.index_size_mb:.2f} MB</li>
                </ul>
            </div>
            ''' if health_status.index_stats else ''}
            
            <div style="margin-top: 30px;">
                <a href="/">← Back to Search</a>
            </div>
        </body>
        </html>
        """
        
        return HTMLResponse(content=html_content)
        
    except Exception as e:
        error_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Health Check Error</title>
            <style>body {{ font-family: Arial, sans-serif; margin: 40px; }}</style>
        </head>
        <body>
            <h1>Health Check Error</h1>
            <p>Error getting system status: {str(e)}</p>
            <a href="/">← Back to Search</a>
        </body>
        </html>
        """
        return HTMLResponse(content=error_html, status_code=500)


def main():
    """Run the web interface development server."""
    import uvicorn
    from search_engine import app
    from config import config
    
    # Add web interface to the main app
    web_app = create_web_app(app)
    
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print(f"Starting web interface at http://{config.API_HOST}:{config.API_PORT}")
    print(f"API endpoints available at http://{config.API_HOST}:{config.API_PORT}/docs")
    
    uvicorn.run(
        web_app,
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
        log_level=config.LOG_LEVEL.lower()
    )


if __name__ == "__main__":
    main()