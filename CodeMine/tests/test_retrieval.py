import pytest
import numpy as np
import os
import shutil
from chunking.base_parser import CodeChunk
from vectorstore.store import VectorStore

def test_vector_store_save_load_search():
    workspace_id = "test_workspace_99"
    index_dir = "cache/test_workspaces"
    
    # Clean up previous tests
    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)
        
    store = VectorStore(index_dir=index_dir)
    
    # Create mock chunks
    chunk1 = CodeChunk(
        path="auth.py",
        content="def login(): return True",
        function="login",
        class_name=None,
        language="python",
        start_line=1,
        end_line=1
    )
    chunk2 = CodeChunk(
        path="db.py",
        content="def connect(): return None",
        function="connect",
        class_name=None,
        language="python",
        start_line=1,
        end_line=1
    )
    
    # Mock embeddings of size 384
    emb1 = np.zeros(384, dtype=np.float32)
    emb1[0] = 1.0  # Make them orthogonal
    
    emb2 = np.zeros(384, dtype=np.float32)
    emb2[10] = 1.0
    
    embeddings = np.vstack([emb1, emb2])
    
    # Add to store
    store.add_chunks([chunk1, chunk2], embeddings)
    
    # Search with query close to chunk1
    query_emb = np.zeros(384, dtype=np.float32)
    query_emb[0] = 0.9
    query_emb[1] = 0.1
    
    results = store.search(query_emb, k=1)
    assert len(results) == 1
    assert results[0][0].function == "login"
    
    # Save the store
    store.save(workspace_id)
    assert os.path.exists(os.path.join(index_dir, workspace_id, "index.faiss"))
    assert os.path.exists(os.path.join(index_dir, workspace_id, "metadata.json"))
    
    # Load into a new store instance
    new_store = VectorStore(index_dir=index_dir)
    success = new_store.load(workspace_id)
    assert success is True
    assert len(new_store.chunks) == 2
    
    # Search loaded store
    results = new_store.search(query_emb, k=1)
    assert len(results) == 1
    assert results[0][0].function == "login"
    
    # Cleanup
    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)
