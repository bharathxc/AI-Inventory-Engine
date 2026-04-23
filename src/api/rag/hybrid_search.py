from typing import List, Dict, Any
from src.api.rag.vector_store import VectorStore
from src.api.rag.data_generator import get_all_documents
from src.api.cache.redis_client import RedisClient
import hashlib

class HybridSearch:
    def __init__(self):
        self.vector_store = VectorStore()
        self.cache = RedisClient()
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the vector store with synthetic data."""
        if self._initialized:
            return True
        
        success = self.vector_store.initialize()
        if success:
            documents = get_all_documents()
            self.vector_store.add_documents(documents)
            self._initialized = True
        return success

    def search(self, query: str, use_cache: bool = True) -> Dict[str, Any]:
        """Perform hybrid search with caching."""
        cache_key = self._generate_cache_key(query)
        
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                cached["cached"] = True
                return cached
        
        if not self._initialized:
            self.initialize()
        
        results = self.vector_store.search(query, n_results=5)
        
        response = {
            "query": query,
            "results": results,
            "cached": False,
        }
        
        if use_cache and results:
            self.cache.set(cache_key, response, expire=300)
        
        return response

    def _generate_cache_key(self, query: str) -> str:
        """Generate a cache key for the query."""
        return f"rag:query:{hashlib.md5(query.encode()).hexdigest()[:16]}"