from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from chunking.base_parser import CodeChunk
from vectorstore.store import VectorStore
from embeddings.embedder import LocalEmbedder

class CodeRetriever:
    def __init__(self, store: VectorStore, embedder: LocalEmbedder):
        self.store = store
        self.embedder = embedder

    def search(
        self,
        query: str,
        k: int = 5,
        language_filter: Optional[str] = None,
        path_filter: Optional[str] = None,
        class_filter: Optional[str] = None,
        function_filter: Optional[str] = None
    ) -> List[Tuple[CodeChunk, float]]:
        """
        Retrieves top-K relevant code chunks for a natural language query,
        supporting metadata pre-filtering by retrieving a larger pool and filtering post-search.
        """
        # Generate query embedding
        query_embedding = self.embedder.embed_chunks([query])[0]
        
        # If filters are active, fetch a larger pool of candidates to filter
        has_filters = any([language_filter, path_filter, class_filter, function_filter])
        search_k = max(k * 10, 100) if has_filters else k

        raw_results = self.store.search(query_embedding, k=search_k)
        
        filtered_results = []
        for chunk, similarity in raw_results:
            # Normalize cosine similarity to [0.0, 1.0]
            confidence = max(0.0, min(1.0, similarity))
            
            # Apply filters
            if language_filter and chunk.language.lower() != language_filter.lower():
                continue
                
            if path_filter and path_filter.lower() not in chunk.path.lower():
                continue
                
            if class_filter:
                if not chunk.class_name or class_filter.lower() not in chunk.class_name.lower():
                    continue
                    
            if function_filter:
                if not chunk.function or function_filter.lower() not in chunk.function.lower():
                    continue
                    
            filtered_results.append((chunk, confidence))
            
            # Stop once we have reached the requested K
            if len(filtered_results) == k:
                break
                
        return filtered_results
