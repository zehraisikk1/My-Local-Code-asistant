import os
import pickle
import hashlib
from typing import List
import numpy as np

class LocalEmbedder:
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = cache_dir
        self.cache_file = os.path.join(cache_dir, "chunk_embeddings.pkl")
        self.model = None
        self.embedding_dim = 384  # Dimension of all-MiniLM-L6-v2
        self.chunk_cache = {}
        self._load_cache()

    def _load_model(self):
        """Lazy load the sentence-transformer model to save RAM."""
        if self.model is None:
            # We import here so we don't slow down imports when embedding isn't run yet
            from sentence_transformers import SentenceTransformer
            # Force CPU execution since requirements say CPU-only/8GB RAM
            self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

    def _load_cache(self):
        """Loads cached chunk embeddings from disk."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    self.chunk_cache = pickle.load(f)
            except Exception:
                self.chunk_cache = {}
        else:
            self.chunk_cache = {}

    def _save_cache(self):
        """Saves cached chunk embeddings to disk."""
        os.makedirs(self.cache_dir, exist_ok=True)
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.chunk_cache, f)
        except Exception:
            pass

    def _get_text_hash(self, text: str) -> str:
        """Returns the MD5 hash of text."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def embed_chunks(self, chunks_text: List[str], batch_size: int = 64, progress_callback=None) -> np.ndarray:
        """
        Generates embeddings for a list of text chunks.
        Uses batching, caches individual chunks, and updates progress.
        """
        self._load_model()
        
        num_chunks = len(chunks_text)
        embeddings = np.zeros((num_chunks, self.embedding_dim), dtype=np.float32)
        
        # Identify which chunks are missing from the cache
        missing_indices = []
        missing_texts = []
        
        for idx, text in enumerate(chunks_text):
            text_hash = self._get_text_hash(text)
            if text_hash in self.chunk_cache:
                embeddings[idx] = self.chunk_cache[text_hash]
            else:
                missing_indices.append(idx)
                missing_texts.append(text)
        
        # If there are missing embeddings, generate them in batches
        if missing_texts:
            num_missing = len(missing_texts)
            for i in range(0, num_missing, batch_size):
                batch_texts = missing_texts[i:i + batch_size]
                
                # Call transformer model
                batch_embeddings = self.model.encode(batch_texts, batch_size=len(batch_texts), show_progress_bar=False)
                
                # Save to results and update cache
                for j, emb in enumerate(batch_embeddings):
                    original_idx = missing_indices[i + j]
                    embeddings[original_idx] = emb
                    
                    text_hash = self._get_text_hash(batch_texts[j])
                    self.chunk_cache[text_hash] = emb
                
                # Update progress callback if provided
                if progress_callback:
                    # Map progress relative to missing items
                    progress_callback(min(i + batch_size, num_missing), num_missing)
            
            # Save updated cache back to disk
            self._save_cache()
            
        elif progress_callback:
            # All were cached, report 100%
            progress_callback(10, 10)
            
        return embeddings
