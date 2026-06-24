import os
import re
from typing import List, Tuple, Dict, Any, Optional
from chunking.base_parser import CodeChunk
from retriever.search import CodeRetriever
from qa.llm import OllamaClient

class QAPipeline:
    def __init__(self, retriever: CodeRetriever, ollama_client: OllamaClient):
        self.retriever = retriever
        self.ollama_client = ollama_client

    def answer_question(
        self,
        question: str,
        k: int = 5,
        mode: str = "Retrieval",
        selected_model: Optional[str] = None,
        language_filter: Optional[str] = None,
        path_filter: Optional[str] = None,
        class_filter: Optional[str] = None,
        function_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Processes a natural language question.
        Returns a dictionary containing the synthesized answer, retrieved chunks,
        confidence scores, and whether a fallback was triggered.
        """
        # 1. Retrieve relevant code chunks
        results = self.retriever.search(
            query=question,
            k=k,
            language_filter=language_filter,
            path_filter=path_filter,
            class_filter=class_filter,
            function_filter=function_filter
        )

        if not results:
            return {
                "answer": "No relevant code chunks were found in the codebase matching your query.",
                "chunks": [],
                "mode": mode,
                "fallback_triggered": False
            }

        # 2. Check if LLM Mode is requested and available
        fallback_triggered = False
        actual_mode = mode
        
        if mode == "LLM":
            if not self.ollama_client.is_available():
                fallback_triggered = True
                actual_mode = "Retrieval"
            elif not selected_model:
                # Fallback if no model was selected
                fallback_triggered = True
                actual_mode = "Retrieval"
            else:
                available_models = self.ollama_client.list_models()
                # Check if selected model exists in Ollama
                if selected_model not in available_models:
                    # Look for substring match
                    matched_model = next((m for m in available_models if selected_model in m), None)
                    if matched_model:
                        selected_model = matched_model
                    else:
                        fallback_triggered = True
                        actual_mode = "Retrieval"

        # 3. Generate answer based on active mode
        if actual_mode == "LLM":
            answer = self._generate_llm_answer(question, results, selected_model)
        else:
            answer = self._generate_retrieval_answer(question, results)

        return {
            "answer": answer,
            "chunks": results,
            "mode": actual_mode,
            "fallback_triggered": fallback_triggered
        }

    def _generate_retrieval_answer(self, question: str, results: List[Tuple[CodeChunk, float]]) -> str:
        """
        Rule-based synthesis of retrieved chunks to build a descriptive markdown answer without an LLM.
        """
        # Sort results by confidence
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
        
        # Build synthesis
        lines = []
        lines.append("### 🔍 Codebase Search Results (Retrieval Mode)")
        lines.append(f"Found **{len(sorted_results)}** relevant code blocks. Here is the synthesized explanation:\n")
        
        # 1. Highlight where the implementations are found
        lines.append("#### 📂 Matching Locations")
        locations = []
        for i, (chunk, confidence) in enumerate(sorted_results):
            entity = f"module-level block"
            if chunk.function:
                entity = f"function `{chunk.function}()`"
            elif chunk.class_name:
                entity = f"class `{chunk.class_name}` definition"
                
            locations.append(
                f"{i+1}. **[{chunk.path}](file://{chunk.path})** (lines {chunk.start_line}–{chunk.end_line}) "
                f"containing {entity} *(Confidence: {confidence * 100:.1f}%)*"
            )
        lines.extend(locations)
        lines.append("")

        # 2. Detailed summary per matched file
        lines.append("#### 📝 Extracted Code Analysis")
        for i, (chunk, confidence) in enumerate(sorted_results):
            lines.append(f"##### {i+1}. {os.path.basename(chunk.path)} | Lines {chunk.start_line}–{chunk.end_line}")
            
            # Context headers
            context_details = []
            if chunk.class_name:
                context_details.append(f"**Class:** `{chunk.class_name}`")
            if chunk.function:
                context_details.append(f"**Function:** `{chunk.function}`")
            context_details.append(f"**Language:** `{chunk.language}`")
            lines.append(" • ".join(context_details))

            # Deduce docstrings or high-level comment description from the chunk content
            docstring = self._extract_docstring_or_comments(chunk.content, chunk.language)
            if docstring:
                lines.append(f"\n> **Overview from code documentation:**\n> {docstring}\n")
            
            # Show a list of imported libraries or dependencies if any in the block
            imports = self._extract_imports_and_calls(chunk.content, chunk.language)
            if imports:
                lines.append(f"*Key elements referenced:* {', '.join([f'`{imp}`' for imp in imports])}")
            
            # Expandable Code block
            lines.append(f"```python\n{chunk.content}\n```")
            lines.append("---")
            
        return "\n".join(lines)

    def _generate_llm_answer(self, question: str, results: List[Tuple[CodeChunk, float]], model: str) -> str:
        """
        Compiles the query and retrieved context into an instruction prompt, then queries Ollama.
        """
        system_prompt = (
            "You are CodePilot, a production-quality local assistant for understanding codebases.\n"
            "Your goal is to answer the user's question about the codebase using ONLY the provided code context.\n"
            "Do not make up facts or extrapolate beyond what is shown in the code.\n"
            "If the answer cannot be found in the context, explicitly state: "
            "\"I could not find the answer to this question in the retrieved code chunks.\"\n"
            "Do not hallucinate."
        )

        context_blocks = []
        for i, (chunk, confidence) in enumerate(results):
            block = (
                f"--- CONTEXT BLOCK {i+1} ---\n"
                f"File: {chunk.path} (Lines {chunk.start_line}-{chunk.end_line})\n"
                f"Language: {chunk.language}\n"
                f"Class: {chunk.class_name or 'None'} | Function: {chunk.function or 'None'}\n"
                f"Code:\n"
                f"{chunk.content}\n"
                f"---------------------------\n"
            )
            context_blocks.append(block)

        context_str = "\n".join(context_blocks)
        
        prompt = (
            f"Here is the retrieved code context from the project:\n\n"
            f"{context_str}\n"
            f"Question: {question}\n\n"
            f"Please answer the question. Cite the files and line numbers where appropriate."
        )

        return self.ollama_client.generate(model=model, prompt=prompt, system=system_prompt)

    def _extract_docstring_or_comments(self, content: str, language: str) -> Optional[str]:
        """Helper to extract docstrings or header comments from code to explain what it does."""
        # Clean comment patterns
        docstring_lines = []
        
        # Look for python triple quotes
        if language.lower() == 'python':
            py_doc_match = re.search(r'"""(.*?)"""', content, re.DOTALL)
            if py_doc_match:
                return py_doc_match.group(1).strip()
            py_doc_match_single = re.search(r"'''(.*?)'''", content, re.DOTALL)
            if py_doc_match_single:
                return py_doc_match_single.group(1).strip()

        # Fallback: scan lines for comment strings
        lines = content.splitlines()
        for line in lines[:8]:  # inspect first 8 lines
            cleaned = line.strip()
            if cleaned.startswith('#'):
                docstring_lines.append(cleaned.lstrip('#').strip())
            elif cleaned.startswith('//'):
                docstring_lines.append(cleaned.lstrip('/').strip())
            elif cleaned.startswith('*') and not cleaned.startswith('*/'):
                docstring_lines.append(cleaned.lstrip('*').strip())
            elif cleaned.startswith('/*'):
                docstring_lines.append(cleaned.lstrip('/*').strip())

        if docstring_lines:
            return " ".join([l for l in docstring_lines if l])
        return None

    def _extract_imports_and_calls(self, content: str, language: str) -> List[str]:
        """Extracts imports or key call expressions to list referenced APIs."""
        referenced = []
        lines = content.splitlines()
        
        # Py imports
        py_import_rx = re.compile(r'^(?:import\s+(\w+)|from\s+(\w+)\s+import)')
        # JS/TS imports
        js_import_rx = re.compile(r'(?:import\s+.*?from\s+[\'"](.+?)[\'"]|require\s*\(\s*[\'"](.+?)[\'"]\s*\))')
        
        for line in lines:
            line_str = line.strip()
            if language.lower() == 'python':
                m = py_import_rx.match(line_str)
                if m:
                    referenced.append(m.group(1) or m.group(2))
            elif language.lower() in {'javascript', 'typescript', 'typescriptreact', 'javascriptreact'}:
                m = js_import_rx.search(line_str)
                if m:
                    referenced.append(m.group(1) or m.group(2))
                    
        return list(set(referenced))[:5]  # return top 5
