import os
from .base_parser import BaseParser
from .python_parser import PythonParser
from .generic_parser import GenericParser

EXT_TO_LANG = {
    '.py': 'python',
    '.js': 'javascript',
    '.ts': 'typescript',
    '.tsx': 'typescriptreact',
    '.jsx': 'javascriptreact',
    '.java': 'java',
    '.go': 'go',
    '.cpp': 'cpp',
    '.c': 'c',
    '.cs': 'csharp',
    '.php': 'php',
    '.html': 'html',
    '.css': 'css',
    '.sql': 'sql',
    '.json': 'json',
    '.yaml': 'yaml',
    '.yml': 'yaml',
    '.md': 'markdown'
}

def get_parser_for_file(file_path: str) -> BaseParser:
    """Returns the parser class corresponding to the file extension."""
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    if ext == '.py':
        return PythonParser()
        
    lang = EXT_TO_LANG.get(ext, 'text')
    return GenericParser(language=lang)
