"""Vector storage and HNSW index for similarity search."""
import os
import logging
import pickle
import numpy as np
import hnswlib
from typing import List, Tuple, Optional, Dict, Any
import threading
import time
from models import DocumentEmbedding, TextChunk, SearchResult
from config import config

logger = logging.getLogger(__name__)


class HNSWIndex:
    """HNSW index for fast approximate nearest neighbor search."""
    
    def __init__(self, 
                 dimension: int,
                 max_elements: int = 1000000,
                 M: int = 16,
                 ef_construction: int = 200,
                 ef: int = 50):
        """Initialize HNSW index."""
        self.dimension = dimension
        self.max_elements = max_elements
        self.M = M
        self.ef_construction = ef_construction
        self.ef = ef
        
        self.index: Optional[hnswlib.Index] = None
        self.id_to_metadata: Dict[int, Dict[str, Any]] = {}
        self.chunk_id_to_internal_id: Dict[str, int] = {}
        self.internal_id_to_chunk_id: Dict[int, str] = {}
        self.next_internal_id = 0
        
        self._lock = threading.RLock()
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize the HNSW index."""
        with self._lock:
            if self._initialized:
                return
                
            logger.info(f"Initializing HNSW index (dim={self.dimension}, max_elements={self.max_elements})")
            
            self.index = hnswlib.Index(space='cosine', dim=self.dimension)
            self.index.init_index(
                max_elements=self.max_elements,
                M=self.M,
                ef_construction=self.ef_construction
            )
            self.index.set_ef(self.ef)
            
            self._initialized = True
            logger.info("HNSW index initialized successfully")
    
    def add_embeddings(self, embeddings: List[DocumentEmbedding], metadata: List[Dict[str, Any]]) -> None:
        """Add embeddings to the index."""
        if not self._initialized:
            raise RuntimeError("Index not initialized. Call initialize() first.")
        
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        with self._lock:
            vectors = []
            internal_ids = []
            
            for i, embedding in enumerate(embeddings):
                # Skip if already exists
                if embedding.chunk_id in self.chunk_id_to_internal_id:
                    logger.debug(f"Embedding {embedding.chunk_id} already exists, skipping")
                    continue
                
                # Assign internal ID
                internal_id = self.next_internal_id
                self.next_internal_id += 1
                
                # Store mappings
                self.chunk_id_to_internal_id[embedding.chunk_id] = internal_id
                self.internal_id_to_chunk_id[internal_id] = embedding.chunk_id
                self.id_to_metadata[internal_id] = metadata[i]
                
                # Prepare for batch insertion
                vectors.append(embedding.embedding)
                internal_ids.append(internal_id)
            
            if vectors:
                # Convert to numpy array
                vectors_array = np.array(vectors, dtype=np.float32)
                
                # Add to index
                self.index.add_items(vectors_array, internal_ids)
                logger.info(f"Added {len(vectors)} embeddings to index")
    
    def search(self, 
               query_embedding: List[float], 
               k: int = 10,
               ef: Optional[int] = None) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search for similar embeddings."""
        if not self._initialized:
            raise RuntimeError("Index not initialized")
        
        with self._lock:
            if self.index.get_current_count() == 0:
                return []
            
            # Set ef for this query if specified
            if ef is not None:
                self.index.set_ef(ef)
            
            # Perform search
            query_vector = np.array([query_embedding], dtype=np.float32)
            internal_ids, distances = self.index.knn_query(query_vector, k=k)
            
            # Convert results
            results = []
            for internal_id, distance in zip(internal_ids[0], distances[0]):
                chunk_id = self.internal_id_to_chunk_id.get(internal_id)
                metadata = self.id_to_metadata.get(internal_id, {})
                
                if chunk_id:
                    # Convert distance to similarity score (cosine distance -> cosine similarity)
                    similarity = 1.0 - distance
                    results.append((chunk_id, similarity, metadata))
            
            return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        with self._lock:
            if not self._initialized:
                return {"initialized": False}
            
            return {
                "initialized": True,
                "total_elements": self.index.get_current_count(),
                "max_elements": self.max_elements,
                "dimension": self.dimension,
                "M": self.M,
                "ef_construction": self.ef_construction,
                "ef": self.ef
            }
    
    def save(self, filepath: str) -> None:
        """Save index to file."""
        with self._lock:
            if not self._initialized:
                raise RuntimeError("Cannot save uninitialized index")
            
            logger.info(f"Saving HNSW index to {filepath}")
            
            # Create directory if needed
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save HNSW index
            self.index.save_index(filepath)
            
            # Save metadata
            metadata_file = filepath + ".metadata"
            with open(metadata_file, 'wb') as f:
                pickle.dump({
                    'id_to_metadata': self.id_to_metadata,
                    'chunk_id_to_internal_id': self.chunk_id_to_internal_id,
                    'internal_id_to_chunk_id': self.internal_id_to_chunk_id,
                    'next_internal_id': self.next_internal_id,
                    'dimension': self.dimension,
                    'max_elements': self.max_elements,
                    'M': self.M,
                    'ef_construction': self.ef_construction,
                    'ef': self.ef
                }, f)
            
            logger.info("Index saved successfully")
    
    def load(self, filepath: str) -> None:
        """Load index from file."""
        with self._lock:
            logger.info(f"Loading HNSW index from {filepath}")
            
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Index file not found: {filepath}")
            
            metadata_file = filepath + ".metadata"
            if not os.path.exists(metadata_file):
                raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
            
            # Load metadata
            with open(metadata_file, 'rb') as f:
                metadata = pickle.load(f)
            
            self.id_to_metadata = metadata['id_to_metadata']
            self.chunk_id_to_internal_id = metadata['chunk_id_to_internal_id']
            self.internal_id_to_chunk_id = metadata['internal_id_to_chunk_id']
            self.next_internal_id = metadata['next_internal_id']
            self.dimension = metadata['dimension']
            self.max_elements = metadata['max_elements']
            self.M = metadata['M']
            self.ef_construction = metadata['ef_construction']
            self.ef = metadata['ef']
            
            # Initialize and load HNSW index
            self.index = hnswlib.Index(space='cosine', dim=self.dimension)
            self.index.load_index(filepath, max_elements=self.max_elements)
            self.index.set_ef(self.ef)
            
            self._initialized = True
            logger.info(f"Index loaded successfully ({self.index.get_current_count()} elements)")


class VectorStore:
    """Vector store that combines HNSW index with chunk metadata."""
    
    def __init__(self, dimension: int):
        """Initialize vector store."""
        self.dimension = dimension
        self.hnsw_index = HNSWIndex(
            dimension=dimension,
            max_elements=config.DEFAULT_TOP_K * 1000,  # Reasonable default
            M=config.HNSW_M,
            ef_construction=config.HNSW_EF_CONSTRUCTION,
            ef=config.HNSW_EF
        )
        self.chunk_store: Dict[str, TextChunk] = {}
        self._lock = threading.RLock()
    
    def initialize(self) -> None:
        """Initialize the vector store."""
        self.hnsw_index.initialize()
    
    def add_chunks_with_embeddings(self, 
                                  chunks: List[TextChunk], 
                                  embeddings: List[DocumentEmbedding]) -> None:
        """Add chunks and their embeddings to the store."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        with self._lock:
            # Store chunks
            for chunk in chunks:
                self.chunk_store[chunk.id] = chunk
            
            # Prepare metadata for HNSW index
            metadata = []
            for chunk in chunks:
                metadata.append({
                    'chunk_id': chunk.id,
                    'page_id': chunk.page_id,
                    'semantic_type': chunk.semantic_type,
                    'chunk_index': chunk.chunk_index
                })
            
            # Add to HNSW index
            self.hnsw_index.add_embeddings(embeddings, metadata)
            
            logger.info(f"Added {len(chunks)} chunks to vector store")
    
    def search(self, 
              query_embedding: List[float], 
              top_k: int = 10,
              filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search for similar chunks."""
        # Search in HNSW index
        search_results = self.hnsw_index.search(
            query_embedding, 
            k=min(top_k * 2, 100)  # Get more results for filtering
        )
        
        # Convert to SearchResult objects
        results = []
        rank = 1
        
        for chunk_id, similarity, metadata in search_results:
            # Get chunk data
            chunk = self.chunk_store.get(chunk_id)
            if not chunk:
                continue
            
            # Apply filters if specified
            if filters:
                if not self._passes_filters(chunk, metadata, filters):
                    continue
            
            # Create search result
            result = SearchResult(
                page_id=chunk.page_id,
                chunk_id=chunk_id,
                url="",  # Would be populated from page metadata
                title="",  # Would be populated from page metadata  
                snippet=chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
                context=chunk.context[:300] + "..." if len(chunk.context) > 300 else chunk.context,
                score=similarity,
                rank=rank
            )
            
            results.append(result)
            rank += 1
            
            if len(results) >= top_k:
                break
        
        return results
    
    def _passes_filters(self, 
                       chunk: TextChunk, 
                       metadata: Dict[str, Any], 
                       filters: Dict[str, Any]) -> bool:
        """Check if chunk passes the given filters."""
        # Example filters
        if 'semantic_type' in filters:
            if chunk.semantic_type not in filters['semantic_type']:
                return False
        
        if 'page_id' in filters:
            if chunk.page_id not in filters['page_id']:
                return False
        
        return True
    
    def get_chunk(self, chunk_id: str) -> Optional[TextChunk]:
        """Get a chunk by ID."""
        with self._lock:
            return self.chunk_store.get(chunk_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        with self._lock:
            hnsw_stats = self.hnsw_index.get_stats()
            
            return {
                'total_chunks': len(self.chunk_store),
                'hnsw_index': hnsw_stats,
                'dimension': self.dimension
            }
    
    def save(self, filepath: str) -> None:
        """Save vector store to file."""
        with self._lock:
            # Save HNSW index
            self.hnsw_index.save(filepath)
            
            # Save chunk store
            chunks_file = filepath + ".chunks"
            with open(chunks_file, 'wb') as f:
                pickle.dump(self.chunk_store, f)
            
            logger.info("Vector store saved successfully")
    
    def load(self, filepath: str) -> None:
        """Load vector store from file."""
        with self._lock:
            # Load HNSW index
            self.hnsw_index.load(filepath)
            
            # Load chunk store
            chunks_file = filepath + ".chunks"
            if os.path.exists(chunks_file):
                with open(chunks_file, 'rb') as f:
                    self.chunk_store = pickle.load(f)
            
            logger.info("Vector store loaded successfully")


def main():
    """Test the vector store."""
    from models import TextChunk, DocumentEmbedding
    import hashlib
    import random
    
    # Create test data
    test_chunks = []
    test_embeddings = []
    
    for i in range(10):
        chunk_id = hashlib.sha256(f"test_chunk_{i}".encode()).hexdigest()
        
        chunk = TextChunk(
            id=chunk_id,
            page_id=f"page_{i // 3}",  # 3-4 chunks per page
            content=f"This is test content for chunk {i}. It contains some information.",
            context=f"Test Document. This is test content for chunk {i}. It contains some information.",
            chunk_index=i,
            start_position=i * 100,
            end_position=(i + 1) * 100,
            semantic_type="paragraph"
        )
        test_chunks.append(chunk)
        
        # Random embedding for testing
        embedding_vector = [random.random() for _ in range(384)]  # 384-dim like all-MiniLM-L6-v2
        
        embedding = DocumentEmbedding(
            chunk_id=chunk_id,
            embedding=embedding_vector,
            model_name="test-model"
        )
        test_embeddings.append(embedding)
    
    # Test vector store
    try:
        vector_store = VectorStore(dimension=384)
        vector_store.initialize()
        
        # Add data
        vector_store.add_chunks_with_embeddings(test_chunks, test_embeddings)
        
        # Test search
        query_embedding = [random.random() for _ in range(384)]
        results = vector_store.search(query_embedding, top_k=5)
        
        print(f"Search returned {len(results)} results")
        for result in results:
            print(f"- {result.chunk_id[:8]}... (score: {result.score:.4f})")
        
        # Test stats
        stats = vector_store.get_stats()
        print(f"\nVector store stats: {stats}")
        
        # Test save/load
        test_path = "./test_index.bin"
        vector_store.save(test_path)
        print("Saved vector store")
        
        # Load in new instance
        new_store = VectorStore(dimension=384)
        new_store.load(test_path)
        
        # Test search on loaded store
        results2 = new_store.search(query_embedding, top_k=5)
        print(f"Loaded store search returned {len(results2)} results")
        
        # Cleanup
        import glob
        for file in glob.glob("./test_index.bin*"):
            os.remove(file)
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        print("Note: This test requires the hnswlib library to be available.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()