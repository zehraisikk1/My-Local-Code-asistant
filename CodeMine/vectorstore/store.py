import os
import json
import faiss
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from chunking.base_parser import CodeChunk

class VectorStore:
    def __init__(self, index_dir: str = "cache/workspaces"):
        self.index_dir = index_dir
        self.index = None
        self.chunks: List[CodeChunk] = []

    def _get_paths(self, workspace_id: str) -> Tuple[str, str]:
        folder = os.path.join(self.index_dir, workspace_id)
        index_path = os.path.join(folder, "index.faiss")
        meta_path = os.path.join(folder, "metadata.json")
        return index_path, meta_path

    def add_chunks(self, chunks: List[CodeChunk], embeddings: np.ndarray):
        """
        Adds code chunks and their embeddings to the FAISS index.
        Normalizes embeddings to perform cosine similarity.
        """
        if len(chunks) == 0:
            return

        self.chunks.extend(chunks)
        dim = embeddings.shape[1]

        # Convert to float32 (FAISS requirement)
        embeddings_f32 = embeddings.astype('float32')
        # Normalize vectors for cosine similarity (Inner Product)
        faiss.normalize_L2(embeddings_f32)

        if self.index is None:
            # IndexFlatIP computes Inner Product. Combined with L2 normalization,
            # this represents exact Cosine Similarity.
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(embeddings_f32)

    def save(self, workspace_id: str):
        """Saves the FAISS index and the chunks metadata list to disk."""
        index_path, meta_path = self._get_paths(workspace_id)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)

        if self.index is not None:
            faiss.write_index(self.index, index_path)

        metadata = [chunk.to_dict() for chunk in self.chunks]
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def load(self, workspace_id: str) -> bool:
        """
        Loads the FAISS index and chunks metadata list from disk.
        Returns True if successful, else False.
        """
        index_path, meta_path = self._get_paths(workspace_id)

        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            return False

        try:
            self.index = faiss.read_index(index_path)
            
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                
            self.chunks = []
            for d in metadata:
                self.chunks.append(CodeChunk(
                    path=d['path'],
                    content=d['content'],
                    function=d['function'],
                    class_name=d['class'],  # matches the 'class' key used in to_dict()
                    language=d['language'],
                    start_line=d['start_line'],
                    end_line=d['end_line']
                ))
            return True
        except Exception:
            self.index = None
            self.chunks = []
            return False

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[CodeChunk, float]]:
        """
        Searches the vector store for top-K closest chunks.
        Query embedding is normalized before search.
        """
        if self.index is None or not self.chunks:
            return []

        # Ensure query is float32 and shape is (1, dim)
        query = query_embedding.astype('float32')
        if len(query.shape) == 1:
            query = np.expand_dims(query, axis=0)

        # Normalize query vector for Cosine Similarity
        faiss.normalize_L2(query)

        # Perform FAISS search
        # D contains similarities (inner product values ranging from -1 to 1)
        # I contains indices of matching vectors
        D, I = self.index.search(query, k)

        results = []
        for sim, idx in zip(D[0], I[0]):
            if idx != -1 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(sim)))
                
        return results
