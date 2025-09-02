"""Embedding generation system using sentence transformers."""
import logging
import asyncio
import time
from typing import List, Optional, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from models import TextChunk, DocumentEmbedding
from config import config

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates embeddings for text chunks using sentence transformers."""
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """Initialize embedding generator."""
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model: Optional[SentenceTransformer] = None
        self.model_loaded = False
        
        logger.info(f"Initializing embedding generator with model: {self.model_name}")
        logger.info(f"Using device: {self.device}")
    
    def load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            start_time = time.time()
            
            self.model = SentenceTransformer(self.model_name, device=self.device)
            
            # Set model to evaluation mode and optimize for inference
            self.model.eval()
            if self.device == 'cuda':
                self.model.half()  # Use FP16 for faster inference on GPU
            
            load_time = time.time() - start_time
            logger.info(f"Model loaded successfully in {load_time:.2f} seconds")
            self.model_loaded = True
            
            # Log model info
            logger.info(f"Model max sequence length: {self.model.get_max_seq_length()}")
            logger.info(f"Model embedding dimension: {self.get_embedding_dimension()}")
            
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension of the loaded model."""
        if not self.model_loaded or not self.model:
            raise RuntimeError("Model not loaded")
        
        # Get dimension from model
        return self.model.get_sentence_embedding_dimension()
    
    def _prepare_texts(self, chunks: List[TextChunk]) -> List[str]:
        """Prepare text chunks for embedding."""
        texts = []
        
        for chunk in chunks:
            # Use context if available, otherwise fall back to content
            text = chunk.context if chunk.context.strip() else chunk.content
            
            # Truncate if necessary (model handles this, but we can pre-process)
            max_length = config.MAX_SEQUENCE_LENGTH
            if len(text) > max_length:
                text = text[:max_length]
            
            texts.append(text)
        
        return texts
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit vectors."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)  # Avoid division by zero
        return embeddings / norms
    
    def generate_embeddings_batch(self, 
                                 chunks: List[TextChunk],
                                 normalize: bool = True,
                                 batch_size: int = 32) -> List[DocumentEmbedding]:
        """Generate embeddings for a batch of chunks."""
        if not self.model_loaded or not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if not chunks:
            return []
        
        try:
            logger.info(f"Generating embeddings for {len(chunks)} chunks")
            start_time = time.time()
            
            # Prepare texts
            texts = self._prepare_texts(chunks)
            
            # Generate embeddings in batches
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Generate embeddings
                with torch.no_grad():
                    batch_embeddings = self.model.encode(
                        batch_texts,
                        batch_size=batch_size,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=normalize
                    )
                
                all_embeddings.append(batch_embeddings)
            
            # Concatenate all batches
            embeddings = np.concatenate(all_embeddings, axis=0)
            
            # Additional normalization if requested
            if normalize:
                embeddings = self._normalize_embeddings(embeddings)
            
            # Create DocumentEmbedding objects
            document_embeddings = []
            for i, chunk in enumerate(chunks):
                embedding = DocumentEmbedding(
                    chunk_id=chunk.id,
                    embedding=embeddings[i].tolist(),
                    model_name=self.model_name
                )
                document_embeddings.append(embedding)
            
            generation_time = time.time() - start_time
            logger.info(f"Generated {len(document_embeddings)} embeddings in {generation_time:.2f} seconds")
            logger.info(f"Average time per embedding: {generation_time/len(chunks)*1000:.2f} ms")
            
            return document_embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def generate_embedding_single(self, text: str, normalize: bool = True) -> List[float]:
        """Generate embedding for a single text."""
        if not self.model_loaded or not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            with torch.no_grad():
                embedding = self.model.encode(
                    [text],
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=normalize
                )
            
            if normalize:
                embedding = self._normalize_embeddings(embedding)
            
            return embedding[0].tolist()
            
        except Exception as e:
            logger.error(f"Error generating single embedding: {e}")
            raise
    
    def compute_similarity(self, 
                          embedding1: List[float], 
                          embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Cosine similarity (assuming normalized vectors)
            similarity = np.dot(vec1, vec2)
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0


class AsyncEmbeddingGenerator:
    """Async wrapper for embedding generation to avoid blocking."""
    
    def __init__(self, embedding_generator: EmbeddingGenerator):
        """Initialize with sync embedding generator."""
        self.generator = embedding_generator
        self.executor = None
    
    async def load_model(self) -> None:
        """Async model loading."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self.generator.load_model)
    
    async def generate_embeddings_batch(self, 
                                       chunks: List[TextChunk],
                                       normalize: bool = True,
                                       batch_size: int = 32) -> List[DocumentEmbedding]:
        """Async batch embedding generation."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            self.generator.generate_embeddings_batch,
            chunks, normalize, batch_size
        )
    
    async def generate_embedding_single(self, 
                                       text: str, 
                                       normalize: bool = True) -> List[float]:
        """Async single embedding generation."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            self.generator.generate_embedding_single,
            text, normalize
        )


class EmbeddingCache:
    """Simple in-memory cache for embeddings."""
    
    def __init__(self, max_size: int = 10000):
        """Initialize cache."""
        self.cache: Dict[str, List[float]] = {}
        self.max_size = max_size
        self.access_order = []
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get embedding from cache."""
        text_hash = self._hash_text(text)
        
        if text_hash in self.cache:
            # Update access order (LRU)
            self.access_order.remove(text_hash)
            self.access_order.append(text_hash)
            return self.cache[text_hash]
        
        return None
    
    def put(self, text: str, embedding: List[float]) -> None:
        """Put embedding in cache."""
        text_hash = self._hash_text(text)
        
        # Remove oldest if cache is full
        if len(self.cache) >= self.max_size and text_hash not in self.cache:
            oldest = self.access_order.pop(0)
            del self.cache[oldest]
        
        self.cache[text_hash] = embedding
        
        if text_hash in self.access_order:
            self.access_order.remove(text_hash)
        self.access_order.append(text_hash)
    
    def _hash_text(self, text: str) -> str:
        """Generate hash for text."""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()
    
    def clear(self) -> None:
        """Clear cache."""
        self.cache.clear()
        self.access_order.clear()
    
    def size(self) -> int:
        """Get cache size."""
        return len(self.cache)


def main():
    """Test the embedding generator."""
    from models import TextChunk
    import hashlib
    
    # Create test chunks
    test_chunks = [
        TextChunk(
            id=hashlib.sha256("test1".encode()).hexdigest(),
            page_id="test_page",
            content="This is a test sentence for embedding generation.",
            context="Test Document. This is a test sentence for embedding generation.",
            chunk_index=0,
            start_position=0,
            end_position=50,
            semantic_type="paragraph"
        ),
        TextChunk(
            id=hashlib.sha256("test2".encode()).hexdigest(),
            page_id="test_page",
            content="Another test sentence with different content.",
            context="Test Document. Another test sentence with different content.",
            chunk_index=1,
            start_position=51,
            end_position=100,
            semantic_type="paragraph"
        )
    ]
    
    # Test embedding generation
    generator = EmbeddingGenerator()
    
    try:
        generator.load_model()
        
        # Generate embeddings
        embeddings = generator.generate_embeddings_batch(test_chunks)
        
        print(f"Generated {len(embeddings)} embeddings")
        print(f"Embedding dimension: {len(embeddings[0].embedding)}")
        
        # Test similarity
        similarity = generator.compute_similarity(
            embeddings[0].embedding,
            embeddings[1].embedding
        )
        print(f"Similarity between embeddings: {similarity:.4f}")
        
        # Test single embedding
        single_embedding = generator.generate_embedding_single("Test query")
        print(f"Single embedding dimension: {len(single_embedding)}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        print("Note: This test requires the sentence-transformers library and model to be available.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()