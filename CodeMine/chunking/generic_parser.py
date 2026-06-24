import re
import bisect
from typing import List, Optional, Tuple
from .base_parser import BaseParser, CodeChunk

class GenericParser(BaseParser):
    def __init__(self, language: str):
        super().__init__(language=language)

    def parse(self, file_content: str, rel_path: str) -> List[CodeChunk]:
        lines = file_content.splitlines()
        if not lines:
            return []

        # If it's a brace-based language, try to extract semantic blocks
        brace_extensions = {
            'js', 'ts', 'tsx', 'jsx', 'java', 'go', 'cpp', 'c', 'cs', 'php',
            'javascript', 'typescript', 'java', 'go', 'c++', 'c', 'c#', 'php'
        }
        
        lang = self.language.lower()
        if lang in brace_extensions:
            try:
                chunks = self._parse_brace_blocks(file_content, rel_path)
                if chunks:
                    return chunks
            except Exception:
                pass  # Fall back to sliding window

        return self._fallback_chunk(file_content, rel_path)

    def _parse_brace_blocks(self, file_content: str, rel_path: str) -> List[CodeChunk]:
        """
        Parses functions and classes by scanning signatures and tracking brace balances.
        Supports extraction of nested methods within class blocks.
        """
        lines = file_content.splitlines()
        chunks: List[CodeChunk] = []
        parsed_ranges: List[Tuple[int, int]] = []

        # Regex definitions
        class_rx = re.compile(r'\bclass\s+([A-Za-z0-9_]+)')
        js_func_rx = re.compile(r'\bfunction\s+([A-Za-z0-9_]+)\b|const\s+([A-Za-z0-9_]+)\s*=\s*(?:async\s*)?\(.*?\)\s*=>')
        go_func_rx = re.compile(r'\bfunc\s+(?:\(.*?\)\s+)?([A-Za-z0-9_]+)\b')
        php_func_rx = re.compile(r'\bfunction\s+([A-Za-z0-9_]+)\b')
        cpp_java_func_rx = re.compile(r'\b(?!(?:if|for|while|switch|catch|synchronized|lock|using|return|else|elseif)\b)([A-Za-z0-9_]+)\s*\(.*?\)\s*(?:const)?\s*\{?')

        ignored_keywords = {'if', 'for', 'while', 'switch', 'catch', 'synchronized', 'lock', 'using', 'return', 'else', 'elseif'}

        # Precompute character offset to line mappings
        line_starts = []
        curr_offset = 0
        for line in lines:
            line_starts.append(curr_offset)
            curr_offset += len(line) + 1  # include newline char
        
        total_len = len(file_content)
        total_lines = len(lines)

        def get_line_num(char_idx: int) -> int:
            return bisect.bisect_right(line_starts, char_idx)

        def find_matching_brace(start_char_idx: int) -> Optional[int]:
            """Finds matching closing brace while ignoring string literals and comments."""
            brace_count = 0
            in_single_quote = False
            in_double_quote = False
            in_backtick = False
            in_line_comment = False
            in_block_comment = False
            
            i = start_char_idx
            while i < total_len:
                char = file_content[i]
                
                # Check for line comments
                if in_line_comment:
                    if char == '\n':
                        in_line_comment = False
                    i += 1
                    continue
                
                # Check for block comments
                if in_block_comment:
                    if char == '*' and i + 1 < total_len and file_content[i + 1] == '/':
                        in_block_comment = False
                        i += 2
                    else:
                        i += 1
                    continue
                
                # Check for string escapes
                if (in_single_quote or in_double_quote or in_backtick) and char == '\\':
                    i += 2
                    continue
                
                # Check string quotes
                if in_single_quote:
                    if char == "'":
                        in_single_quote = False
                    i += 1
                    continue
                if in_double_quote:
                    if char == '"':
                        in_double_quote = False
                    i += 1
                    continue
                if in_backtick:
                    if char == '`':
                        in_backtick = False
                    i += 1
                    continue
                
                # Detect start of comments or strings
                if char == '/' and i + 1 < total_len:
                    if file_content[i + 1] == '/':
                        in_line_comment = True
                        i += 2
                        continue
                    elif file_content[i + 1] == '*':
                        in_block_comment = True
                        i += 2
                        continue
                
                if char == "'":
                    in_single_quote = True
                    i += 1
                    continue
                if char == '"':
                    in_double_quote = True
                    i += 1
                    continue
                if char == '`':
                    in_backtick = True
                    i += 1
                    continue
                
                # Track braces
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        return i
                i += 1
            return None

        # Scan line by line
        line_idx = 0
        while line_idx < total_lines:
            line_num = line_idx + 1
            line = lines[line_idx]
            
            # Check if this line is already covered in parsed ranges
            if any(start <= line_num <= end for start, end in parsed_ranges):
                line_idx += 1
                continue
            
            class_match = class_rx.search(line)
            
            if class_match:
                class_name = class_match.group(1)
                # Find start brace position in file
                line_offset = line_starts[line_idx]
                brace_pos = file_content.find('{', line_offset)
                
                if brace_pos != -1 and brace_pos - line_offset < 500:
                    end_pos = find_matching_brace(brace_pos)
                    if end_pos is not None:
                        class_end_line = get_line_num(end_pos)
                        class_start_line = line_num
                        
                        # Scan for methods inside this class block
                        methods_found = []
                        inner_idx = class_start_line + 1 # start searching from the next line after signature
                        
                        method_rx = re.compile(
                            r'^\s*(?:public|private|protected|static|async|virtual|override|get|set)?\s*'
                            r'([A-Za-z0-9_]+)\s*\(.*?\)\s*(?:const)?\s*\{?'
                        )
                        
                        while inner_idx < class_end_line:
                            inner_line = lines[inner_idx - 1]
                            m = method_rx.search(inner_line)
                            if m:
                                method_name = m.group(1)
                                if method_name not in ignored_keywords and method_name != 'constructor':
                                    inner_offset = line_starts[inner_idx - 1]
                                    m_brace = file_content.find('{', inner_offset)
                                    if m_brace != -1 and m_brace < line_starts[inner_idx]:
                                        m_end_pos = find_matching_brace(m_brace)
                                        if m_end_pos is not None:
                                            m_end_line = get_line_num(m_end_pos)
                                            if m_end_line <= class_end_line:
                                                methods_found.append((inner_idx, m_end_line, method_name))
                                                inner_idx = m_end_line  # Skip processing lines inside method
                            inner_idx += 1
                        
                        # Chunk the class header (up to the first method start)
                        class_header_end = class_end_line
                        if methods_found:
                            first_method_start = min(item[0] for item in methods_found)
                            if first_method_start > class_start_line:
                                class_header_end = first_method_start - 1
                        
                        class_header_content = "\n".join(lines[class_start_line - 1 : class_header_end])
                        if class_header_content.strip():
                            chunks.append(CodeChunk(
                                path=rel_path,
                                content=class_header_content,
                                function=None,
                                class_name=class_name,
                                language=self.language,
                                start_line=class_start_line,
                                end_line=class_header_end
                            ))
                            parsed_ranges.append((class_start_line, class_header_end))
                        
                        # Add class method chunks
                        for m_start, m_end, m_name in methods_found:
                            m_content = "\n".join(lines[m_start - 1 : m_end])
                            if m_content.strip():
                                chunks.append(CodeChunk(
                                    path=rel_path,
                                    content=m_content,
                                    function=m_name,
                                    class_name=class_name,
                                    language=self.language,
                                    start_line=m_start,
                                    end_line=m_end
                                ))
                                parsed_ranges.append((m_start, m_end))
                        
                        # Mark entire class range as parsed to avoid duplicate processing of global lines
                        parsed_ranges.append((class_start_line, class_end_line))
                        line_idx = class_end_line
                        continue
            
            # Check standalone function
            func_name = None
            lang_lower = self.language.lower()
            if lang_lower in {'js', 'ts', 'tsx', 'jsx', 'javascript', 'typescript'}:
                m = js_func_rx.search(line)
                if m:
                    func_name = m.group(1) or m.group(2)
            elif lang_lower in {'go'}:
                m = go_func_rx.search(line)
                if m:
                    func_name = m.group(1)
            elif lang_lower in {'php'}:
                m = php_func_rx.search(line)
                if m:
                    func_name = m.group(1)
            else:
                m = cpp_java_func_rx.search(line)
                if m:
                    func_name = m.group(1)
            
            if func_name and func_name not in ignored_keywords:
                # Find start brace position in file
                line_offset = line_starts[line_idx]
                brace_pos = file_content.find('{', line_offset)
                
                if brace_pos != -1 and brace_pos - line_offset < 500:
                    end_pos = find_matching_brace(brace_pos)
                    if end_pos is not None:
                        end_line = get_line_num(end_pos)
                        start_line = line_num
                        
                        content = "\n".join(lines[start_line - 1 : end_line])
                        if content.strip():
                            chunks.append(CodeChunk(
                                path=rel_path,
                                content=content,
                                function=func_name,
                                class_name=None,
                                language=self.language,
                                start_line=start_line,
                                end_line=end_line
                            ))
                            parsed_ranges.append((start_line, end_line))
                            line_idx = end_line
                            continue
            
            line_idx += 1

        # Chunk remaining blocks of code not covered by braces (like declarations, CSS rules, global lines)
        parsed_ranges.sort(key=lambda x: x[0])
        total_lines = len(lines)
        curr = 1
        for start, end in parsed_ranges:
            if start > curr:
                self._add_global_chunks(lines, curr, start - 1, rel_path, chunks)
            curr = max(curr, end + 1)
            
        if curr <= total_lines:
            self._add_global_chunks(lines, curr, total_lines, rel_path, chunks)
            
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
                    language=self.language,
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
                    language=self.language,
                    start_line=i + 1,
                    end_line=end
                ))
            if end == total_lines:
                break
            i += (chunk_size - overlap)
            
        return chunks
