"""HTML content normalization and semantic text extraction."""
import re
import logging
from typing import List, Dict, Any, Optional, Set
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup, Tag, NavigableString
from models import CrawledPage, NormalizedContent
from config import config

logger = logging.getLogger(__name__)


class HTMLNormalizer:
    """Normalizes HTML content according to WHATWG spec subset."""
    
    def __init__(self):
        # Semantic elements to preserve
        self.semantic_elements = {
            'article', 'main', 'section', 'aside', 'nav', 'header', 'footer',
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'p', 'div', 'span',
            'ul', 'ol', 'li', 'dl', 'dt', 'dd',
            'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td',
            'blockquote', 'pre', 'code',
            'strong', 'em', 'b', 'i', 'u',
            'a', 'br'
        }
        
        # Elements to remove completely
        self.remove_elements = {
            'script', 'style', 'noscript', 'iframe', 'embed', 'object',
            'form', 'input', 'textarea', 'button', 'select', 'option',
            'img', 'video', 'audio', 'canvas', 'svg',
            'meta', 'link', 'title', 'base'
        }
        
        # Chrome/navigation elements (heuristic classes and IDs)
        self.chrome_patterns = {
            'nav', 'navigation', 'menu', 'sidebar', 'footer', 'header',
            'banner', 'toolbar', 'breadcrumb', 'pagination', 'advertisement',
            'ads', 'social', 'share', 'comment', 'related', 'recommended'
        }
    
    def _is_chrome_element(self, element: Tag) -> bool:
        """Check if element is likely chrome/navigation."""
        if not isinstance(element, Tag):
            return False
        
        # Check role
        role = element.get('role', '').lower()
        if role in {'navigation', 'banner', 'complementary', 'contentinfo'}:
            return True
        
        # Check classes and IDs
        classes = ' '.join(element.get('class', [])).lower()
        element_id = element.get('id', '').lower()
        
        for pattern in self.chrome_patterns:
            if pattern in classes or pattern in element_id:
                return True
        
        return False
    
    def _apply_site_specific_rules(self, soup: BeautifulSoup, url: str) -> BeautifulSoup:
        """Apply site-specific normalization rules."""
        parsed_url = urlparse(url)
        domain = parsed_url.netloc.lower()
        
        # Wikipedia specific rules
        if 'wikipedia.org' in domain:
            # Remove reference links
            for ref in soup.find_all('sup', class_='reference'):
                ref.decompose()
            
            # Remove edit links
            for edit_link in soup.find_all(class_='mw-editsection'):
                edit_link.decompose()
            
            # Remove navigation boxes
            for navbox in soup.find_all(class_='navbox'):
                navbox.decompose()
            
            # Remove infoboxes (they're often formatting-heavy)
            for infobox in soup.find_all('table', class_='infobox'):
                infobox.decompose()
            
            # Remove hatnotes
            for hatnote in soup.find_all(class_='hatnote'):
                hatnote.decompose()
        
        return soup
    
    def _extract_main_content(self, soup: BeautifulSoup) -> Optional[Tag]:
        """Extract the main content area."""
        # Try semantic elements first
        main_content = soup.find('main')
        if main_content:
            return main_content
        
        article = soup.find('article')
        if article:
            return article
        
        # Try role-based selection
        content_area = soup.find(attrs={'role': 'main'})
        if content_area:
            return content_area
        
        # Fallback to body or full content
        return soup.find('body') or soup
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not text:
            return ""
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Remove excessive punctuation
        text = re.sub(r'[^\w\s\.,;:!?()-]', '', text)
        
        return text
    
    def _extract_semantic_elements(self, element: Tag) -> List[Dict[str, Any]]:
        """Extract semantic structure information."""
        semantic_data = []
        
        if not isinstance(element, Tag):
            return semantic_data
        
        # Headings
        if element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            semantic_data.append({
                'type': 'heading',
                'level': int(element.name[1]),
                'text': self._clean_text(element.get_text()),
                'id': element.get('id', '')
            })
        
        # Tables
        elif element.name == 'table':
            table_data = self._extract_table_data(element)
            if table_data:
                semantic_data.append(table_data)
        
        # Lists
        elif element.name in ['ul', 'ol']:
            list_items = []
            for li in element.find_all('li', recursive=False):
                list_items.append(self._clean_text(li.get_text()))
            
            semantic_data.append({
                'type': 'list',
                'list_type': element.name,
                'items': list_items
            })
        
        # Blockquotes
        elif element.name == 'blockquote':
            semantic_data.append({
                'type': 'blockquote',
                'text': self._clean_text(element.get_text()),
                'cite': element.get('cite', '')
            })
        
        # Code blocks
        elif element.name == 'pre':
            code_text = element.get_text()
            if code_text.strip():
                semantic_data.append({
                    'type': 'code_block',
                    'text': code_text,
                    'language': element.get('class', [''])[0] if element.get('class') else ''
                })
        
        # Process children
        for child in element.children:
            if isinstance(child, Tag):
                semantic_data.extend(self._extract_semantic_elements(child))
        
        return semantic_data
    
    def _extract_table_data(self, table: Tag) -> Optional[Dict[str, Any]]:
        """Extract structured data from tables."""
        try:
            rows = []
            headers = []
            
            # Extract headers
            header_row = table.find('tr')
            if header_row:
                for th in header_row.find_all(['th', 'td']):
                    headers.append(self._clean_text(th.get_text()))
            
            # Extract data rows
            for tr in table.find_all('tr')[1:]:  # Skip header row
                row_data = []
                for td in tr.find_all(['td', 'th']):
                    row_data.append(self._clean_text(td.get_text()))
                if row_data:
                    rows.append(row_data)
            
            if rows:
                return {
                    'type': 'table',
                    'headers': headers,
                    'rows': rows
                }
        
        except Exception as e:
            logger.warning(f"Error extracting table data: {e}")
        
        return None
    
    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract all links from the page."""
        links = []
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            absolute_url = urljoin(base_url, href)
            links.append(absolute_url)
        
        return list(set(links))  # Deduplicate
    
    def _extract_metadata(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """Extract page metadata."""
        metadata = {}
        
        # OpenGraph tags
        for og_tag in soup.find_all('meta', property=lambda x: x and x.startswith('og:')):
            prop = og_tag.get('property', '').replace('og:', '')
            content = og_tag.get('content', '')
            if prop and content:
                metadata[f'og_{prop}'] = content
        
        # Standard meta tags
        meta_tags = {
            'description': soup.find('meta', attrs={'name': 'description'}),
            'keywords': soup.find('meta', attrs={'name': 'keywords'}),
            'author': soup.find('meta', attrs={'name': 'author'}),
        }
        
        for key, tag in meta_tags.items():
            if tag and tag.get('content'):
                metadata[key] = tag['content']
        
        # Title
        title_tag = soup.find('title')
        if title_tag:
            metadata['title'] = self._clean_text(title_tag.get_text())
        
        return metadata
    
    def normalize_page(self, page: CrawledPage) -> NormalizedContent:
        """Normalize a crawled page to clean structured content."""
        try:
            # Parse HTML
            soup = BeautifulSoup(page.html, 'lxml')
            
            # Apply site-specific rules
            soup = self._apply_site_specific_rules(soup, page.url)
            
            # Remove unwanted elements
            for element_type in self.remove_elements:
                for element in soup.find_all(element_type):
                    element.decompose()
            
            # Extract main content area
            main_content = self._extract_main_content(soup)
            if not main_content:
                raise ValueError("No main content found")
            
            # Remove chrome elements
            chrome_elements = []
            for element in main_content.find_all():
                if isinstance(element, Tag) and self._is_chrome_element(element):
                    chrome_elements.append(element)
            
            for element in chrome_elements:
                element.decompose()
            
            # Extract title
            title = page.title or self._extract_metadata(soup).get('title', '')
            if not title:
                h1 = main_content.find('h1')
                title = self._clean_text(h1.get_text()) if h1 else urlparse(page.url).path
            
            # Extract clean text content
            main_text = self._clean_text(main_content.get_text())
            
            # Extract semantic elements
            semantic_elements = self._extract_semantic_elements(main_content)
            
            # Extract metadata
            metadata = self._extract_metadata(soup)
            
            # Extract links
            links = self._extract_links(main_content, page.url)
            
            return NormalizedContent(
                page_id=page.id,
                title=title,
                main_content=main_text,
                semantic_elements=semantic_elements,
                meta_data=metadata,
                links=links
            )
        
        except Exception as e:
            logger.error(f"Error normalizing page {page.url}: {e}")
            raise


def main():
    """Test the normalizer."""
    # Mock crawled page
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sample Page</title>
        <meta name="description" content="This is a sample page">
    </head>
    <body>
        <nav>Navigation menu</nav>
        <main>
            <h1>Main Heading</h1>
            <p>This is the main content of the page. It contains useful information.</p>
            <h2>Subheading</h2>
            <p>More content here with <strong>important</strong> information.</p>
            <ul>
                <li>List item 1</li>
                <li>List item 2</li>
            </ul>
            <table>
                <tr><th>Header 1</th><th>Header 2</th></tr>
                <tr><td>Data 1</td><td>Data 2</td></tr>
            </table>
        </main>
        <footer>Footer content</footer>
        <script>alert('test');</script>
    </body>
    </html>
    """
    
    from datetime import datetime
    from models import ProcessingState
    
    page = CrawledPage(
        id="test123",
        url="https://example.com/test",
        title="Sample Page",
        content="",
        html=sample_html,
        status_code=200,
        headers={},
        crawl_timestamp=datetime.utcnow(),
        processing_state=ProcessingState.CRAWLING
    )
    
    normalizer = HTMLNormalizer()
    normalized = normalizer.normalize_page(page)
    
    print("Title:", normalized.title)
    print("Content length:", len(normalized.main_content))
    print("Semantic elements:", len(normalized.semantic_elements))
    print("Links:", len(normalized.links))
    print("\nFirst 200 chars of content:")
    print(normalized.main_content[:200])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()