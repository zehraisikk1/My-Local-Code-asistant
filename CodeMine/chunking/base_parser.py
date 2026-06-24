from dataclasses import dataclass, asdict
from typing import List, Optional
from abc import ABC, abstractmethod

@dataclass
class CodeChunk:
    path: str
    content: str
    function: Optional[str]
    class_name: Optional[str]
    language: str
    start_line: int
    end_line: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d['class'] = d.pop('class_name')
        return d

class BaseParser(ABC):
    def __init__(self, language: str):
        self.language = language

    @abstractmethod
    def parse(self, file_content: str, rel_path: str) -> List[CodeChunk]:
        """
        Parses source code file content and splits it into semantic chunks (functions/classes)
        or falls back to window-based chunks.
        """
        pass
