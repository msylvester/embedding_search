"""Text chunking with semantic context preservation."""
import spacy
import logging
from typing import List, Dict, Any, Optional
from models import NormalizedContent, TextChunk
from config import config
import hashlib

logger = logging.getLogger(__name__)


class SemanticChunker:
    """Chunks text while preserving semantic context."""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize with spaCy model for sentence segmentation."""
        try:
            self.nlp = spacy.load(model_name)
            # Disable unnecessary components for speed
            self.nlp.disable_pipes(['tagger', 'parser', 'ner', 'lemmatizer'])
        except OSError:
            logger.error(f"spaCy model {model_name} not found. Please install with: python -m spacy download {model_name}")
            raise
        
        self.max_chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
    
    def _generate_chunk_id(self, page_id: str, chunk_index: int) -> str:
        """Generate unique chunk ID."""
        chunk_key = f"{page_id}_{chunk_index}"
        return hashlib.sha256(chunk_key.encode()).hexdigest()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using spaCy."""
        doc = self.nlp(text)
        sentences = []
        
        for sent in doc.sents:
            sentence_text = sent.text.strip()
            if sentence_text and len(sentence_text) > 10:  # Filter very short sentences
                sentences.append(sentence_text)
        
        return sentences
    
    def _build_semantic_context(self, 
                               content: NormalizedContent, 
                               sentence_idx: int, 
                               sentences: List[str]) -> str:
        """Build semantic context for a sentence."""
        context_parts = []
        
        # Add relevant headings
        current_section = self._find_current_section(content, sentence_idx, sentences)
        if current_section:
            context_parts.extend(current_section)
        
        # Add preceding sentences for context (limited)
        context_window = 2
        start_idx = max(0, sentence_idx - context_window)
        
        for i in range(start_idx, sentence_idx):
            if i < len(sentences):
                context_parts.append(sentences[i])
        
        # Add the target sentence
        context_parts.append(sentences[sentence_idx])
        
        return ' '.join(context_parts)
    
    def _find_current_section(self, 
                             content: NormalizedContent, 
                             sentence_idx: int, 
                             sentences: List[str]) -> List[str]:
        """Find the current section hierarchy for context."""
        # This is a simplified version - in a full implementation,
        # you'd track position mapping between original structure and sentences
        
        current_headings = []
        target_sentence = sentences[sentence_idx]
        
        # Look for headings in semantic elements
        for element in content.semantic_elements:
            if element.get('type') == 'heading':
                heading_text = element.get('text', '')
                if heading_text:
                    # Simple heuristic: if sentence appears after heading in text
                    main_text_pos = content.main_content.find(target_sentence)
                    heading_pos = content.main_content.find(heading_text)
                    
                    if heading_pos != -1 and main_text_pos != -1 and heading_pos < main_text_pos:
                        level = element.get('level', 1)
                        # Keep only relevant hierarchy
                        current_headings = [h for h in current_headings if h['level'] < level]
                        current_headings.append({
                            'level': level,
                            'text': heading_text
                        })
        
        return [h['text'] for h in current_headings]
    
    def _create_chunks_from_sentences(self, 
                                    sentences: List[str], 
                                    content: NormalizedContent) -> List[TextChunk]:
        """Create overlapping chunks from sentences."""
        chunks = []
        current_chunk_sentences = []
        current_chunk_length = 0
        chunk_index = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            # If adding this sentence would exceed max chunk size, finalize current chunk
            if (current_chunk_length + sentence_length > self.max_chunk_size and 
                current_chunk_sentences):
                
                # Create chunk
                chunk_text = ' '.join(current_chunk_sentences)
                context = self._build_semantic_context(content, i - len(current_chunk_sentences), sentences)
                
                chunk = TextChunk(
                    id=self._generate_chunk_id(content.page_id, chunk_index),
                    page_id=content.page_id,
                    content=chunk_text,
                    context=context,
                    chunk_index=chunk_index,
                    start_position=0,  # Would need position mapping for exact positions
                    end_position=len(chunk_text),
                    semantic_type="paragraph"
                )
                chunks.append(chunk)
                
                # Prepare for next chunk with overlap
                overlap_sentences = current_chunk_sentences[-self.chunk_overlap:] if self.chunk_overlap > 0 else []
                current_chunk_sentences = overlap_sentences
                current_chunk_length = sum(len(s) for s in overlap_sentences)
                chunk_index += 1
            
            current_chunk_sentences.append(sentence)
            current_chunk_length += sentence_length
        
        # Handle remaining sentences
        if current_chunk_sentences:
            chunk_text = ' '.join(current_chunk_sentences)
            context = self._build_semantic_context(content, len(sentences) - 1, sentences)
            
            chunk = TextChunk(
                id=self._generate_chunk_id(content.page_id, chunk_index),
                page_id=content.page_id,
                content=chunk_text,
                context=context,
                chunk_index=chunk_index,
                start_position=0,
                end_position=len(chunk_text),
                semantic_type="paragraph"
            )
            chunks.append(chunk)
        
        return chunks
    
    def _create_table_chunks(self, content: NormalizedContent) -> List[TextChunk]:
        """Create chunks from table data with proper context."""
        table_chunks = []
        chunk_index = 1000  # Start at high number to avoid conflicts
        
        for element in content.semantic_elements:
            if element.get('type') == 'table':
                headers = element.get('headers', [])
                rows = element.get('rows', [])
                
                if not rows:
                    continue
                
                # Create context with headers
                header_context = f"Table headers: {', '.join(headers)}" if headers else ""
                
                # Create chunks for each row
                for i, row in enumerate(rows):
                    if len(row) == len(headers):
                        # Create structured representation
                        row_text = ', '.join([f"{headers[j]}: {row[j]}" for j in range(len(row))])
                    else:
                        row_text = ', '.join(row)
                    
                    full_context = f"{header_context}\n{row_text}" if header_context else row_text
                    
                    chunk = TextChunk(
                        id=self._generate_chunk_id(content.page_id, chunk_index),
                        page_id=content.page_id,
                        content=row_text,
                        context=full_context,
                        chunk_index=chunk_index,
                        start_position=0,
                        end_position=len(row_text),
                        semantic_type="table_row"
                    )
                    table_chunks.append(chunk)
                    chunk_index += 1
        
        return table_chunks
    
    def _create_list_chunks(self, content: NormalizedContent) -> List[TextChunk]:
        """Create chunks from list items with context."""
        list_chunks = []
        chunk_index = 2000  # Start at high number to avoid conflicts
        
        for element in content.semantic_elements:
            if element.get('type') == 'list':
                list_type = element.get('list_type', 'ul')
                items = element.get('items', [])
                
                # Find preceding heading for context
                context_heading = ""
                # This is simplified - would need better position tracking
                
                for item in items:
                    if len(item.strip()) > 5:  # Filter very short items
                        full_context = f"{context_heading}\nList item: {item}" if context_heading else f"List item: {item}"
                        
                        chunk = TextChunk(
                            id=self._generate_chunk_id(content.page_id, chunk_index),
                            page_id=content.page_id,
                            content=item,
                            context=full_context,
                            chunk_index=chunk_index,
                            start_position=0,
                            end_position=len(item),
                            semantic_type="list_item"
                        )
                        list_chunks.append(chunk)
                        chunk_index += 1
        
        return list_chunks
    
    def chunk_content(self, content: NormalizedContent) -> List[TextChunk]:
        """Chunk normalized content into semantic units."""
        try:
            all_chunks = []
            
            # Main text chunks (sentences)
            if content.main_content:
                sentences = self._split_into_sentences(content.main_content)
                if sentences:
                    text_chunks = self._create_chunks_from_sentences(sentences, content)
                    all_chunks.extend(text_chunks)
            
            # Table chunks
            table_chunks = self._create_table_chunks(content)
            all_chunks.extend(table_chunks)
            
            # List chunks
            list_chunks = self._create_list_chunks(content)
            all_chunks.extend(list_chunks)
            
            logger.info(f"Created {len(all_chunks)} chunks for page {content.page_id}")
            return all_chunks
            
        except Exception as e:
            logger.error(f"Error chunking content for page {content.page_id}: {e}")
            raise


class StatementChainer:
    """Identifies sentence dependencies for context chaining."""
    
    def __init__(self):
        """Initialize statement chainer."""
        # In a full implementation, this would load a trained DistilBERT model
        # For now, we'll use heuristic rules
        self.dependency_patterns = [
            # Pronouns that reference previous sentences
            r'\b(it|this|that|they|these|those)\b',
            # Temporal references
            r'\b(then|after|before|meanwhile|subsequently)\b',
            # Causal references  
            r'\b(therefore|thus|consequently|as a result)\b',
            # Continuation words
            r'\b(also|additionally|furthermore|moreover)\b'
        ]
    
    def find_dependencies(self, sentences: List[str]) -> Dict[int, List[int]]:
        """Find dependencies between sentences."""
        dependencies = {}
        
        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()
            dependent_indices = []
            
            # Check for dependency patterns
            for pattern in self.dependency_patterns:
                if re.search(pattern, sentence_lower):
                    # Simple heuristic: depend on previous sentence
                    if i > 0:
                        dependent_indices.append(i - 1)
                    break
            
            if dependent_indices:
                dependencies[i] = dependent_indices
        
        return dependencies
    
    def build_context_chain(self, sentences: List[str], target_idx: int) -> List[str]:
        """Build context chain for a target sentence."""
        dependencies = self.find_dependencies(sentences)
        
        context_chain = []
        visited = set()
        
        def collect_dependencies(idx):
            if idx in visited or idx < 0 or idx >= len(sentences):
                return
            
            visited.add(idx)
            
            # Add dependencies first
            if idx in dependencies:
                for dep_idx in dependencies[idx]:
                    collect_dependencies(dep_idx)
            
            context_chain.append(sentences[idx])
        
        collect_dependencies(target_idx)
        return context_chain


def main():
    """Test the chunker."""
    from models import NormalizedContent
    
    # Mock normalized content
    content = NormalizedContent(
        page_id="test123",
        title="Test Document",
        main_content="""
        This is a test document. It contains multiple sentences that should be chunked properly.
        
        The chunking algorithm should preserve semantic context. This means that related sentences
        are grouped together in a meaningful way.
        
        Furthermore, the system should handle different types of content. Tables and lists require
        special handling to maintain their structure.
        
        In conclusion, proper chunking is essential for good search results.
        """,
        semantic_elements=[
            {
                'type': 'heading',
                'level': 1,
                'text': 'Test Document'
            },
            {
                'type': 'table',
                'headers': ['Name', 'Value'],
                'rows': [['Item 1', 'Value 1'], ['Item 2', 'Value 2']]
            }
        ],
        meta_data={},
        links=[]
    )
    
    chunker = SemanticChunker()
    chunks = chunker.chunk_content(content)
    
    print(f"Created {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1} ({chunk.semantic_type}):")
        print(f"Content: {chunk.content[:100]}...")
        print(f"Context: {chunk.context[:150]}...")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import re
    main()