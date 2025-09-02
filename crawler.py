"""Web crawler with respect for robots.txt and rate limiting."""
import asyncio
import aiohttp
import logging
from typing import Set, Optional, List, Dict, Any
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser
from datetime import datetime
import time
import hashlib
from models import CrawledPage, CrawlRequest, ProcessingState
from config import config

logger = logging.getLogger(__name__)


class RobotChecker:
    """Handles robots.txt checking for domains."""
    
    def __init__(self):
        self._robots_cache: Dict[str, RobotFileParser] = {}
        self._cache_expiry: Dict[str, float] = {}
        self._cache_ttl = 3600  # 1 hour
    
    async def can_fetch(self, url: str, user_agent: str) -> bool:
        """Check if we can fetch the given URL according to robots.txt."""
        parsed = urlparse(url)
        domain = f"{parsed.scheme}://{parsed.netloc}"
        
        # Check cache
        if domain in self._robots_cache:
            if time.time() < self._cache_expiry.get(domain, 0):
                try:
                    return self._robots_cache[domain].can_fetch(user_agent, url)
                except Exception:
                    return True  # Default to allowing if robots.txt parsing fails
        
        # Fetch robots.txt
        robots_url = urljoin(domain, "/robots.txt")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.get(robots_url) as response:
                    if response.status == 200:
                        robots_txt = await response.text()
                        rp = RobotFileParser()
                        rp.set_url(robots_url)
                        rp.read_robots_txt(robots_txt)
                        self._robots_cache[domain] = rp
                        self._cache_expiry[domain] = time.time() + self._cache_ttl
                        return rp.can_fetch(user_agent, url)
        except Exception as e:
            logger.warning(f"Failed to fetch robots.txt for {domain}: {e}")
        
        return True  # Default to allowing if robots.txt can't be fetched


class URLFilter:
    """Filters URLs based on various criteria."""
    
    def __init__(self):
        self.excluded_extensions = {
            '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
            '.zip', '.rar', '.tar', '.gz', '.7z',
            '.jpg', '.jpeg', '.png', '.gif', '.svg', '.webp',
            '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv',
            '.exe', '.msi', '.deb', '.rpm', '.dmg'
        }
        self.excluded_domains = {
            'facebook.com', 'twitter.com', 'instagram.com', 'linkedin.com',
            'youtube.com', 'tiktok.com', 'pinterest.com'
        }
    
    def is_valid_url(self, url: str) -> bool:
        """Check if URL should be crawled."""
        try:
            parsed = urlparse(url)
            
            # Must be HTTP/HTTPS
            if parsed.scheme not in ('http', 'https'):
                return False
            
            # Must have valid netloc
            if not parsed.netloc:
                return False
            
            # Check excluded domains
            domain = parsed.netloc.lower()
            for excluded in self.excluded_domains:
                if excluded in domain:
                    return False
            
            # Check file extensions
            path = parsed.path.lower()
            for ext in self.excluded_extensions:
                if path.endswith(ext):
                    return False
            
            return True
            
        except Exception:
            return False
    
    def normalize_url(self, url: str) -> str:
        """Normalize URL for deduplication."""
        parsed = urlparse(url.lower().strip())
        
        # Remove fragment
        normalized = urlunparse((
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip('/') or '/',
            parsed.params,
            parsed.query,
            ''  # Remove fragment
        ))
        
        return normalized


class WebCrawler:
    """Asynchronous web crawler with rate limiting and politeness."""
    
    def __init__(self):
        self.robot_checker = RobotChecker()
        self.url_filter = URLFilter()
        self.visited_urls: Set[str] = set()
        self.domain_last_request: Dict[str, float] = {}
        self.session: Optional[aiohttp.ClientSession] = None
        
    async def __aenter__(self):
        """Async context manager entry."""
        connector = aiohttp.TCPConnector(limit=config.MAX_CONCURRENT_REQUESTS)
        timeout = aiohttp.ClientTimeout(total=30)
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={'User-Agent': config.USER_AGENT}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def _respect_rate_limit(self, url: str):
        """Ensure we respect rate limits per domain."""
        parsed = urlparse(url)
        domain = parsed.netloc
        
        if domain in self.domain_last_request:
            elapsed = time.time() - self.domain_last_request[domain]
            if elapsed < config.CRAWL_DELAY:
                await asyncio.sleep(config.CRAWL_DELAY - elapsed)
        
        self.domain_last_request[domain] = time.time()
    
    async def fetch_page(self, url: str) -> Optional[CrawledPage]:
        """Fetch a single web page."""
        try:
            # Normalize URL
            normalized_url = self.url_filter.normalize_url(url)
            
            # Check if already visited
            if normalized_url in self.visited_urls:
                logger.debug(f"URL already visited: {url}")
                return None
            
            # Validate URL
            if not self.url_filter.is_valid_url(url):
                logger.debug(f"URL filtered out: {url}")
                return None
            
            # Check robots.txt
            if not await self.robot_checker.can_fetch(url, config.USER_AGENT):
                logger.debug(f"Robots.txt disallows: {url}")
                return None
            
            # Rate limiting
            await self._respect_rate_limit(url)
            
            # Mark as visited
            self.visited_urls.add(normalized_url)
            
            # Fetch the page
            logger.info(f"Fetching: {url}")
            async with self.session.get(url) as response:
                html = await response.text()
                
                # Create page record
                page = CrawledPage(
                    id=hashlib.sha256(normalized_url.encode()).hexdigest(),
                    url=normalized_url,
                    content="",  # Will be extracted during normalization
                    html=html,
                    status_code=response.status,
                    headers=dict(response.headers),
                    crawl_timestamp=datetime.utcnow(),
                    processing_state=ProcessingState.CRAWLING
                )
                
                return page
                
        except asyncio.TimeoutError:
            logger.warning(f"Timeout fetching: {url}")
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
        
        return None
    
    async def extract_links(self, html: str, base_url: str) -> List[str]:
        """Extract links from HTML content."""
        from bs4 import BeautifulSoup
        
        try:
            soup = BeautifulSoup(html, 'lxml')
            links = []
            
            # Extract href links
            for link in soup.find_all('a', href=True):
                href = link['href']
                absolute_url = urljoin(base_url, href)
                if self.url_filter.is_valid_url(absolute_url):
                    links.append(self.url_filter.normalize_url(absolute_url))
            
            return list(set(links))  # Deduplicate
            
        except Exception as e:
            logger.error(f"Error extracting links from {base_url}: {e}")
            return []
    
    async def crawl_urls(self, start_urls: List[str], max_pages: int = 100) -> List[CrawledPage]:
        """Crawl multiple URLs with BFS approach."""
        crawl_queue = [CrawlRequest(url=url, depth=0) for url in start_urls]
        crawled_pages = []
        
        while crawl_queue and len(crawled_pages) < max_pages:
            # Process in batches for concurrency
            batch_size = min(config.MAX_CONCURRENT_REQUESTS, len(crawl_queue))
            batch = crawl_queue[:batch_size]
            crawl_queue = crawl_queue[batch_size:]
            
            # Fetch batch concurrently
            tasks = [self.fetch_page(req.url) for req in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for i, result in enumerate(results):
                if isinstance(result, CrawledPage):
                    crawled_pages.append(result)
                    logger.info(f"Crawled page {len(crawled_pages)}: {result.url}")
                    
                    # Extract links for next depth level
                    if batch[i].depth < batch[i].max_depth:
                        try:
                            links = await self.extract_links(result.html, result.url)
                            for link in links[:10]:  # Limit links per page
                                if link not in self.visited_urls:
                                    crawl_queue.append(CrawlRequest(
                                        url=link,
                                        depth=batch[i].depth + 1,
                                        max_depth=batch[i].max_depth
                                    ))
                        except Exception as e:
                            logger.error(f"Error processing links for {result.url}: {e}")
                elif isinstance(result, Exception):
                    logger.error(f"Error crawling {batch[i].url}: {result}")
            
            # Brief pause between batches
            if crawl_queue:
                await asyncio.sleep(0.5)
        
        logger.info(f"Crawling completed. {len(crawled_pages)} pages crawled.")
        return crawled_pages


async def main():
    """Test the crawler."""
    start_urls = [
        "https://docs.python.org/3/",
        "https://fastapi.tiangolo.com/",
        "https://www.wikipedia.org/"
    ]
    
    async with WebCrawler() as crawler:
        pages = await crawler.crawl_urls(start_urls, max_pages=20)
        print(f"Crawled {len(pages)} pages")
        for page in pages[:5]:  # Show first 5
            print(f"- {page.url} ({page.status_code})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())