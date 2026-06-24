import ast
from typing import List, Optional
from .base_parser import BaseParser, CodeChunk

class PythonParser(BaseParser):
    def __init__(self):
        super().__init__(language="python")

    def parse(self, file_content: str, rel_path: str) -> List[CodeChunk]:
        lines = file_content.splitlines()
        if not lines:
            return []
            
        try:
            tree = ast.parse(file_content)
        except Exception:
            # Fall back to sliding window chunker if AST parsing fails
            return self._fallback_chunk(file_content, rel_path)
            
        class ChunkVisitor(ast.NodeVisitor):
            def __init__(self, lines: List[str], rel_path: str):
                self.lines = lines
                self.rel_path = rel_path
                self.chunks: List[CodeChunk] = []
                self.current_class: Optional[str] = None
                self.parsed_ranges = []

            def visit_ClassDef(self, node: ast.ClassDef):
                prev_class = self.current_class
                self.current_class = node.name
                
                class_start = node.lineno
                methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                
                class_header_end = node.end_lineno if hasattr(node, 'end_lineno') and node.end_lineno else class_start
                if methods:
                    first_method_start = min(m.lineno for m in methods)
                    if first_method_start > class_start:
                        class_header_end = first_method_start - 1
                
                header_content = "\n".join(self.lines[class_start - 1 : class_header_end])
                if header_content.strip():
                    self.chunks.append(CodeChunk(
                        path=self.rel_path,
                        content=header_content,
                        function=None,
                        class_name=self.current_class,
                        language="python",
                        start_line=class_start,
                        end_line=class_header_end
                    ))
                    self.parsed_ranges.append((class_start, class_header_end))

                self.generic_visit(node)
                self.current_class = prev_class

            def _visit_function(self, node):
                start = node.lineno
                end = node.end_lineno if hasattr(node, 'end_lineno') and node.end_lineno else start
                content = "\n".join(self.lines[start - 1 : end])
                
                self.chunks.append(CodeChunk(
                    path=self.rel_path,
                    content=content,
                    function=node.name,
                    class_name=self.current_class,
                    language="python",
                    start_line=start,
                    end_line=end
                ))
                self.parsed_ranges.append((start, end))
                self.generic_visit(node)

            def visit_FunctionDef(self, node: ast.FunctionDef):
                self._visit_function(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
                self._visit_function(node)

        visitor = ChunkVisitor(lines, rel_path)
        visitor.visit(tree)
        
        parsed_ranges = sorted(visitor.parsed_ranges, key=lambda x: x[0])
        chunks = visitor.chunks
        
        total_lines = len(lines)
        current_line = 1
        for start, end in parsed_ranges:
            if start > current_line:
                self._add_global_chunks(lines, current_line, start - 1, rel_path, chunks)
            current_line = max(current_line, end + 1)
            
        if current_line <= total_lines:
            self._add_global_chunks(lines, current_line, total_lines, rel_path, chunks)
            
        if not chunks:
            return self._fallback_chunk(file_content, rel_path)
            
        return chunks

    def _add_global_chunks(self, lines: List[str], start: int, end: int, rel_path: str, chunks: List[CodeChunk], chunk_size: int = 50):
        curr = start
        while curr <= end:
            chunk_end = min(curr + chunk_size - 1, end)
            content = "\n".join(lines[curr - 1 : chunk_end])
            if content.strip():
                chunks.append(CodeChunk(
                    path=rel_path,
                    content=content,
                    function=None,
                    class_name=None,
                    language="python",
                    start_line=curr,
                    end_line=chunk_end
                ))
            curr += chunk_size

    def _fallback_chunk(self, file_content: str, rel_path: str) -> List[CodeChunk]:
        lines = file_content.splitlines()
        chunks = []
        chunk_size = 60
        overlap = 15
        
        i = 0
        total_lines = len(lines)
        while i < total_lines:
            end = min(i + chunk_size, total_lines)
            content = "\n".join(lines[i:end])
            if content.strip():
                chunks.append(CodeChunk(
                    path=rel_path,
                    content=content,
                    function=None,
                    class_name=None,
                    language="python",
                    start_line=i + 1,
                    end_line=end
                ))
            if end == total_lines:
                break
            i += (chunk_size - overlap)
            
        return chunks
