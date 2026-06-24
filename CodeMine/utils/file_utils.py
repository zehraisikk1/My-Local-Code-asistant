import os
import zipfile
import shutil
import hashlib
from typing import List, Dict, Any, Set

SUPPORTED_EXTENSIONS: Set[str] = {
    '.py', '.js', '.ts', '.tsx', '.jsx', '.java', '.go', '.cpp', '.c', '.cs',
    '.php', '.html', '.css', '.sql', '.json', '.yaml', '.yml', '.md'
}

EXCLUDE_DIRS: Set[str] = {
    'node_modules', '.git', 'dist', 'build', '.next', 'venv', '.idea', '__pycache__'
}

def get_file_hash(file_path: str) -> str:
    """Calculate MD5 hash of a file to check for caching."""
    hasher = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            buf = f.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(65536)
        return hasher.hexdigest()
    except Exception:
        return ""

def get_workspace_hash(zip_path: str) -> str:
    """Calculate MD5 hash of the ZIP file to uniquely identify the codebase workspace."""
    hasher = hashlib.md5()
    with open(zip_path, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def extract_zip(zip_path: str, extract_to: str) -> str:
    """
    Extracts a ZIP file to a target extraction directory.
    Cleans up the directory if it already exists to ensure fresh extraction.
    """
    if os.path.exists(extract_to):
        shutil.rmtree(extract_to)
    os.makedirs(extract_to, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
        
    return extract_to

def is_excluded(path: str, base_dir: str) -> bool:
    """Check if a path or any of its parent directories are in the exclusion list."""
    rel_path = os.path.relpath(path, base_dir)
    parts = rel_path.split(os.sep)
    for part in parts:
        if part in EXCLUDE_DIRS:
            return True
    return False

def is_binary_file(file_path: str) -> bool:
    """Checks if a file is binary by looking for null bytes in the first 8KB."""
    try:
        with open(file_path, 'rb') as f:
            chunk = f.read(8192)
            if b'\x00' in chunk:
                return True
        return False
    except Exception:
        return True

def get_project_files(project_dir: str) -> List[str]:
    """
    Recursively scans the project directory and returns list of paths to supported,
    non-excluded, non-binary text files.
    """
    files_list = []
    for root, dirs, files in os.walk(project_dir):
        # Modify dirs in-place to avoid walking into excluded directories
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        
        for file in files:
            file_path = os.path.join(root, file)
            _, ext = os.path.splitext(file)
            ext = ext.lower()
            
            if ext in SUPPORTED_EXTENSIONS:
                if not is_excluded(file_path, project_dir) and not is_binary_file(file_path):
                    files_list.append(file_path)
    return sorted(files_list)

def build_file_tree(project_dir: str) -> Dict[str, Any]:
    """
    Builds a nested dictionary representation of the project files for visual file tree in Streamlit.
    """
    project_files = get_project_files(project_dir)
    tree: Dict[str, Any] = {"name": os.path.basename(project_dir.rstrip(os.sep)), "type": "directory", "children": []}
    
    # Map paths to their node references for faster building
    path_map: Dict[str, Dict[str, Any]] = {"": tree}
    
    for file_path in project_files:
        rel_path = os.path.relpath(file_path, project_dir)
        parts = rel_path.split(os.sep)
        
        current_path = ""
        for i, part in enumerate(parts):
            parent_path = current_path
            current_path = os.path.join(parent_path, part) if parent_path else part
            
            if current_path not in path_map:
                is_last = (i == len(parts) - 1)
                node = {
                    "name": part,
                    "type": "file" if is_last else "directory"
                }
                if is_last:
                    node["path"] = rel_path
                else:
                    node["children"] = []
                    
                path_map[parent_path]["children"].append(node)
                path_map[current_path] = node
                
    # Sort children: directories first, then files, both alphabetically
    def sort_tree(node: Dict[str, Any]):
        if "children" in node:
            node["children"].sort(key=lambda x: (0 if x["type"] == "directory" else 1, x["name"].lower()))
            for child in node["children"]:
                sort_tree(child)
                
    sort_tree(tree)
    return tree
