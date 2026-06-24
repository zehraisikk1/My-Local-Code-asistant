# CodePilot 🤖

CodePilot is a production-quality, local GitHub Copilot-style assistant designed to help developers understand and navigate existing codebases. It runs fully locally on standard consumer laptops (CPU-only, 8GB RAM) without requiring paid API keys or external server dependencies.

Users can upload a ZIP file of any software project, extract it into a temporary workspace, visualize the directory structure, index the codebase, and ask questions about the codebase in natural language.

---

## 🏗️ Architecture Diagram

```mermaid
graph TD
    A[Zip Upload] --> B[Workspace Extractor]
    B --> C[Collapsible File Tree]
    B --> D[AST & Generic Block Parser]
    D --> E[Local Embedder - MiniLM-L6-v2]
    E --> F[FAISS Vector Store]
    F --> G[Search & Filtering Retriever]
    G --> H[QA Pipeline Coordinator]
    I[Ollama Client / local LLM] <--> H
    H --> J[Streamlit Chat & Search Interface]
    B --> K[Insights Engine / Architecture Inference]
    K --> J
```

---

## 🌟 Core Features

1. **Intelligent Code Chunking**:
   - Uses Python's standard `ast` module to perform full abstract syntax tree parsing of Python functions and classes.
   - Uses a custom regex-based signature matcher and brace-tracking scanner for JS, TS, JSX, TSX, Java, Go, C++, C, C#, and PHP.
   - Falls back to a line-based sliding window chunker with overlapping boundaries for unsupported languages.

2. **Disk-Cached Local Embedding Pipeline**:
   - Generates 384-dimensional embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`.
   - Caches embeddings on disk using an MD5 hash of chunk content to prevent redundant recalculation.
   - Caches FAISS indexes per ZIP archive hash so re-uploaded workspaces load instantly (0.1 seconds).

3. **FAISS Vector Store**:
   - Maps normalized vector embeddings to semantic chunks.
   - Uses Inner Product similarity (`faiss.IndexFlatIP`) which equates to exact **Cosine Similarity**.
   - Supports metadata-based post-filtering (by Language, File Path, Class, or Function name).

4. **Dual Answer Modes**:
   - **Retrieval Mode**: Runs fully locally on CPU. Synthesizes a structured explanation including matched source file paths, line ranges, function docstrings, referenced dependencies, and exact code snippets.
   - **LLM Mode**: Integrates with local **Ollama** instances (e.g. `gemma:2b`, `phi3`, `tinyllama`). Automatically falls back to Retrieval Mode if Ollama is offline or the model is missing.

5. **Repository Insights Dashboard**:
   - Code statistics (supported file counts, total LOC, function and class tallies).
   - Inferred stack architecture (Frontend, Backend, Database, Authentication patterns, and API designs) by analyzing imports and configuration files (`package.json`, `requirements.txt`, etc.).
   - Visual charts of language distribution and file size summaries.

---

## 📂 Project Structure

```
├── app.py                     # Streamlit web application dashboard & pages
├── requirements.txt           # Python dependency declarations
├── README.md                  # Project documentation and guide
├── chunking/                  # Code parsers and AST splitting
│   ├── __init__.py
│   ├── base_parser.py         # CodeChunk dataclass and BaseParser interface
│   ├── python_parser.py       # AST parser for Python source files
│   ├── generic_parser.py      # Brace-tracker/window parser for TS, JS, Java, etc.
│   └── parser_factory.py      # File extension dispatcher
├── embeddings/                # Embedding generation and cache manager
│   ├── __init__.py
│   └── embedder.py
├── vectorstore/               # FAISS vector database integration
│   ├── __init__.py
│   └── store.py
├── retriever/                 # Search, similarity, and filters controller
│   ├── __init__.py
│   └── search.py
├── qa/                        # QA pipelines and Ollama client
│   ├── __init__.py
│   ├── llm.py
│   └── pipeline.py
├── insights/                  # Dashboard statistics and architecture detector
│   ├── __init__.py
│   └── analyzer.py
├── utils/                     # Extraction, file walking, and tree construction
│   ├── __init__.py
│   └── file_utils.py
└── tests/                     # Unit test suites
    ├── __init__.py
    ├── test_chunking.py
    └── test_retrieval.py
```

---

## ⚙️ Setup and Installation

### Prerequisites
- Python 3.8+
- [Ollama](https://ollama.com/) (Optional, for LLM Q&A mode)
  - Ensure Ollama is running (`ollama serve`) and pull a model:
    ```bash
    ollama pull gemma:2b
    ```

### Installation Steps
1. **Clone or copy the directory**:
   Navigate to the project root directory.

2. **Set up a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Streamlit Web App**:
   ```bash
   streamlit run app.py
   ```

---

## 🧪 Running Unit Tests

Run the test suite using `pytest`:
```bash
pytest tests/
```

---

## 💡 Quick Start Guide

1. **Open the web browser** at the port given by Streamlit (default: `http://localhost:8501`).
2. **Upload** the provided `sample_project.zip` file using the sidebar uploader. The application will unzip, parse, and embed the project automatically (cached files will load instantly on subsequent uploads).
3. **Ask questions** in the Chat tab like:
   - *Where is authentication implemented?*
   - *Explain the payment flow.*
   - *Which functions interact with the database?*
4. **Use Semantic Search** to run queries across code segments and filter by path or programming language.
5. **View Analytics** in the Insights tab to check detected frameworks, lines of code, and largest source files.
