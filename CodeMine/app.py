import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import shutil
import json
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from utils.file_utils import (
    get_workspace_hash,
    extract_zip,
    get_project_files,
    build_file_tree
)
from chunking.parser_factory import get_parser_for_file
from embeddings.embedder import LocalEmbedder
from vectorstore.store import VectorStore
from retriever.search import CodeRetriever
from qa.llm import OllamaClient
from qa.pipeline import QAPipeline
from insights.analyzer import CodebaseAnalyzer

# 1. Page Configuration
st.set_page_config(
    page_title="CodePilot - Local Code Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Premium Custom CSS (Clean Flat Slate & Sky Blue design)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Main font override & typography */
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    line-height: 1.6;
}

/* Sidebar clean dark look */
[data-testid="stSidebar"] {
    background-color: #0b0f17;
    border-right: 1px solid #1e293b;
}

/* Flat Card elements */
.glass-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: none;
    transition: border-color 0.2s ease;
}
.glass-card:hover {
    border-color: #475569;
}

/* Tech tag styling */
.tech-tag {
    display: inline-block;
    background: #334155;
    color: #38bdf8;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 13px;
    font-weight: 500;
    margin: 4px;
    font-family: monospace;
}

/* Metric text design */
.metric-val {
    font-size: 28px;
    font-weight: 700;
    color: #38bdf8;
    font-family: monospace;
}
.metric-lbl {
    font-size: 12px;
    text-transform: uppercase;
    color: #94a3b8;
    letter-spacing: 1px;
}

/* Chat bubble styling */
.chat-bubble-user {
    background: #1e293b;
    border-left: 4px solid #0284c7;
    border-radius: 4px;
    padding: 12px 18px;
    margin: 10px 0px;
    color: #f1f5f9;
}
.chat-bubble-assistant {
    background: #0f172a;
    border-left: 4px solid #64748b;
    border-radius: 4px;
    padding: 12px 18px;
    margin: 10px 0px;
    color: #f1f5f9;
}

/* Custom scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0b0f17;
}
::-webkit-scrollbar-thumb {
    background: #1e293b;
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: #0284c7;
}
</style>

""", unsafe_allow_html=True)

# 3. Cache Backend Services
@st.cache_resource
def get_embedder() -> LocalEmbedder:
    return LocalEmbedder(cache_dir="cache")

@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore(index_dir="cache/workspaces")

@st.cache_resource
def get_ollama_client() -> OllamaClient:
    return OllamaClient()

# 4. Initialize State variables
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'active_workspace_id' not in st.session_state:
    st.session_state.active_workspace_id = None
if 'project_name' not in st.session_state:
    st.session_state.project_name = None
if 'insights' not in st.session_state:
    st.session_state.insights = None
if 'file_tree' not in st.session_state:
    st.session_state.file_tree = None

# Get handles
embedder = get_embedder()
store = get_vector_store()
ollama = get_ollama_client()

retriever = CodeRetriever(store, embedder)
qa_pipeline = QAPipeline(retriever, ollama)

# Helper function to generate structural tree HTML
def get_tree_html(node, indent=0) -> str:
    html = ""
    padding = indent * 16
    if node["type"] == "directory":
        html += f'<div style="padding-left: {padding}px; font-family: monospace; font-size: 13px; margin: 3px 0; color: #FFFFFF;">📁 <b>{node["name"]}/</b></div>'
        for child in node.get("children", []):
            html += get_tree_html(child, indent + 1)
    else:
        html += f'<div style="padding-left: {padding}px; font-family: monospace; font-size: 13px; margin: 3px 0; color: #A0AEC0;">📄 {node["name"]}</div>'
    return html

# 5. Sidebar Layout
st.sidebar.title("CodePilot")
st.sidebar.caption("Local codebase indexing and search")
st.sidebar.markdown("---")

# 5.1 ZIP File Upload Section
uploaded_file = st.sidebar.file_uploader("Upload codebase ZIP", type=["zip"])

load_demo = st.session_state.get("load_demo", False)

if uploaded_file or load_demo:
    # Save zip to local cache
    os.makedirs("cache/uploads", exist_ok=True)
    temp_zip_path = os.path.join("cache/uploads", "sample_project.zip" if load_demo else uploaded_file.name)
    
    if load_demo:
        # Copy local sample_project.zip to target upload path
        shutil.copy("sample_project.zip", temp_zip_path)
        workspace_id = get_workspace_hash(temp_zip_path)
        project_name = "sample_project"
    else:
        with open(temp_zip_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        workspace_id = get_workspace_hash(temp_zip_path)
        project_name = os.path.splitext(uploaded_file.name)[0]

    # Re-indexing logic if workspace changed
    if st.session_state.active_workspace_id != workspace_id:
        st.session_state.chat_history = []  # reset chat
        
        # Load from disk cache if exists
        loaded = store.load(workspace_id)
        
        extracted_path = os.path.join("cache/workspaces", workspace_id, "extracted")
        insights_path = os.path.join("cache/workspaces", workspace_id, "insights.json")
        tree_path = os.path.join("cache/workspaces", workspace_id, "tree.json")
        
        if loaded and os.path.exists(insights_path) and os.path.exists(tree_path):
            # Cache Hit! Load immediately
            with open(insights_path, 'r', encoding='utf-8') as f:
                st.session_state.insights = json.load(f)
            with open(tree_path, 'r', encoding='utf-8') as f:
                st.session_state.file_tree = json.load(f)
                
            st.session_state.active_workspace_id = workspace_id
            st.session_state.project_name = project_name
            st.sidebar.success(f"Loaded '{project_name}' from cache!")
        else:
            # Cache Miss! Extract, chunk, embed
            with st.sidebar.status("🔄 Indexing codebase (first-time setup)...", expanded=True) as status:
                status.write("Unzipping archive...")
                extract_zip(temp_zip_path, extracted_path)
                
                status.write("Analyzing file structures...")
                files = get_project_files(extracted_path)
                
                if not files:
                    st.error("No supported code files found in the ZIP folder.")
                    st.stop()

                # Build visual file tree
                file_tree = build_file_tree(extracted_path)
                st.session_state.file_tree = file_tree
                
                # Dynamic AST chunking
                status.write("Parsing and chunking source files...")
                all_chunks = []
                for file_path in files:
                    rel_path = os.path.relpath(file_path, extracted_path)
                    try:
                        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                            content = f.read()
                        parser = get_parser_for_file(file_path)
                        chunks = parser.parse(content, rel_path)
                        all_chunks.extend(chunks)
                    except Exception as e:
                        # Log error silently and skip
                        pass
                
                if not all_chunks:
                    st.error("Could not parse code lines into chunks.")
                    st.stop()
                
                # Generate embeddings & index progress
                status.write(f"Generating vectors for {len(all_chunks)} chunks...")
                
                # Setup visual progress bar
                progress_bar = st.progress(0.0)
                status_txt = st.empty()
                
                def progress_update(current, total):
                    progress_bar.progress(current / total)
                    status_txt.caption(f"Progress: {current}/{total} chunks embedded")
                
                chunks_text = [chunk.content for chunk in all_chunks]
                embeddings = embedder.embed_chunks(chunks_text, progress_callback=progress_update)
                
                # Save index
                status.write("Building FAISS index...")
                # Instantiate fresh store
                workspace_store = VectorStore(index_dir="cache/workspaces")
                workspace_store.add_chunks(all_chunks, embeddings)
                workspace_store.save(workspace_id)
                
                # Global analyzer metrics
                status.write("Generating repository analytics...")
                analyzer = CodebaseAnalyzer(extracted_path)
                insights = {
                    "stats": analyzer.generate_statistics(),
                    "architecture": analyzer.infer_architecture()
                }
                st.session_state.insights = insights
                
                # Write insights & tree to cache
                with open(insights_path, 'w', encoding='utf-8') as f:
                    json.dump(insights, f, indent=2)
                with open(tree_path, 'w', encoding='utf-8') as f:
                    json.dump(file_tree, f, indent=2)
                
                # Load index back into global context
                store.load(workspace_id)
                
                st.session_state.active_workspace_id = workspace_id
                st.session_state.project_name = project_name
                
                progress_bar.empty()
                status_txt.empty()
                status.update(label="✅ Indexing completed successfully!", state="complete")
            
            st.sidebar.success(f"Project '{project_name}' ready!")

st.sidebar.markdown("---")

# 5.2 Settings & Filters UI
st.sidebar.subheader("⚙️ Settings")

# Model options
ollama_running = ollama.is_available()
qa_mode = st.sidebar.radio("Answer Mode", ["Retrieval (CPU Only)", "LLM (Ollama)"], index=0)

selected_model = None
if qa_mode == "LLM (Ollama)":
    if ollama_running:
        models = ollama.list_models()
        if models:
            selected_model = st.sidebar.selectbox("Select Model", models)
        else:
            st.sidebar.warning("No models found in Ollama. Run `ollama pull tinyllama` or similar.")
            selected_model = st.sidebar.text_input("Enter Model Name (fallback)", "tinyllama")
    else:
        st.sidebar.error("Ollama is offline. Starting in Retrieval fallback.")
        qa_mode = "Retrieval (CPU Only)"

k_val = st.sidebar.slider("Top-K Retrieved Chunks", min_value=1, max_value=15, value=5)

# Retrieval filters
st.sidebar.subheader("🔍 Retrieval Filters")
filter_lang = st.sidebar.text_input("Filter by Language (e.g. python, javascript)", "")
filter_path = st.sidebar.text_input("Filter by File Path keyword", "")
filter_class = st.sidebar.text_input("Filter by Class Name", "")
filter_func = st.sidebar.text_input("Filter by Function Name", "")

# 5.3 System Cleanup Cache
st.sidebar.markdown("<br><br>", unsafe_allow_html=True)
if st.sidebar.button("Clear Disk Cache", type="secondary"):
    if os.path.exists("cache"):
        shutil.rmtree("cache")
    st.cache_resource.clear()
    st.session_state.load_demo = False
    st.session_state.active_workspace_id = None
    st.session_state.project_name = None
    st.session_state.chat_history = []
    st.session_state.insights = None
    st.session_state.file_tree = None
    st.success("Cache cleared!")
    st.rerun()

# 6. Main Dashboard Layout
st.title("CodePilot")

if st.session_state.project_name:
    st.subheader(f"Active Workspace: `{st.session_state.project_name}`")
else:
    st.caption("Analyze and search your codebases locally.")
    
    st.markdown("### Get Started")
    st.markdown("Upload a codebase ZIP file in the sidebar to start searching and querying your project, or test-drive using our pre-packaged demo project.")
    
    if st.button("Load Demo Project", type="primary"):
        st.session_state.load_demo = True
        st.rerun()
            
    st.markdown("---")
    st.markdown("### Features")
    
    st.markdown("""
    - **AST-based Parsing**: Code files are parsed by language-specific grammars into logic blocks (functions and classes) instead of raw line cuts.
    - **Semantic Search**: Code is embedded using a local `all-MiniLM-L6-v2` transformer and stored in a FAISS vector index.
    - **Privacy First**: All data processing is done offline on your CPU. No code or files leave your machine.
    """)
    st.stop()

# 7. Navigation Tabs
tab_chat, tab_search, tab_insights = st.tabs(["💬 Chat", "🔍 Semantic Search", "📊 Insights"])

# ----------------- CHAT TAB -----------------
with tab_chat:
    st.markdown("#### Ask questions about the project architecture or code details")
    
    # Render chat history
    for msg in st.session_state.chat_history:
        role_class = "chat-bubble-user" if msg["role"] == "user" else "chat-bubble-assistant"
        role_label = "👤 You" if msg["role"] == "user" else "🤖 CodePilot"
        
        st.markdown(f"""
        <div class="{role_class}">
            <b>{role_label}</b><br>{msg["content"]}
        </div>
        """, unsafe_allow_html=True)
        
        # Display matching source files inside assistant expander
        if msg["role"] == "assistant" and msg.get("chunks"):
            with st.expander("📂 Retrieved Reference Chunks"):
                for idx, (chunk, conf) in enumerate(msg["chunks"]):
                    st.markdown(f"**Chunk {idx+1}:** `file://{chunk.path}` | Lines {chunk.start_line}-{chunk.end_line} *(Score: {conf*100:.1f}%)*")
                    st.code(chunk.content, language=chunk.language.lower())

    # User chat query input
    user_query = st.chat_input("Explain the database structure or authentication flow...")

    if user_query:
        # User bubble
        st.markdown(f"""
        <div class="chat-bubble-user">
            <b>👤 You</b><br>{user_query}
        </div>
        """, unsafe_allow_html=True)
        
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Synthesize answer
        with st.spinner("Analyzing codebase..."):
            pipeline_mode = "LLM" if qa_mode == "LLM (Ollama)" else "Retrieval"
            
            response = qa_pipeline.answer_question(
                question=user_query,
                k=k_val,
                mode=pipeline_mode,
                selected_model=selected_model,
                language_filter=filter_lang if filter_lang else None,
                path_filter=filter_path if filter_path else None,
                class_filter=filter_class if filter_class else None,
                function_filter=filter_func if filter_func else None
            )
            
        # Display assistant answer
        st.markdown(f"""
        <div class="chat-bubble-assistant">
            <b>🤖 CodePilot</b><br>{response["answer"]}
        </div>
        """, unsafe_allow_html=True)
        
        if response.get("fallback_triggered"):
            st.warning("⚠️ Local Ollama service was unavailable or the model was not found. Automatically fell back to Retrieval Mode.")
            
        with st.expander("📂 Retrieved Reference Chunks", expanded=True):
            for idx, (chunk, conf) in enumerate(response["chunks"]):
                st.markdown(f"**Chunk {idx+1}:** `file://{chunk.path}` | Lines {chunk.start_line}-{chunk.end_line} *(Score: {conf*100:.1f}%)*")
                st.code(chunk.content, language=chunk.language.lower())
                
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response["answer"],
            "chunks": response["chunks"]
        })

# ----------------- SEARCH TAB -----------------
with tab_search:
    st.markdown("#### Perform pure semantic code lookup across the project")
    
    col_search, col_k = st.columns([4, 1])
    with col_search:
        search_query = st.text_input("Enter search keywords or query (e.g. 'JWT validation' or 'SQL retry')", "")
    with col_k:
        search_k = st.number_input("Max results", min_value=1, max_value=50, value=10)
        
    if search_query:
        with st.spinner("Searching vectors..."):
            search_results = retriever.search(
                query=search_query,
                k=search_k,
                language_filter=filter_lang if filter_lang else None,
                path_filter=filter_path if filter_path else None,
                class_filter=filter_class if filter_class else None,
                function_filter=filter_func if filter_func else None
            )
            
        if not search_results:
            st.info("No matching blocks found for the query & filter settings.")
        else:
            st.success(f"Matched {len(search_results)} relevant code blocks!")
            
            for idx, (chunk, score) in enumerate(search_results):
                with st.container():
                    st.markdown(f"""
                    <div class="glass-card">
                        <span style="float: right; color: #00F0FF; font-weight: bold; font-family: monospace;">Match: {score*100:.1f}%</span>
                        <b>{idx+1}. File: <a href="file://{chunk.path}" style="color: #00F0FF;">{chunk.path}</a></b><br>
                        <span style="font-size: 13px; color: #8A99AD;">
                            Class: <code>{chunk.class_name or 'None'}</code> | 
                            Function: <code>{chunk.function or 'None'}</code> | 
                            Lines: <code>{chunk.start_line}-{chunk.end_line}</code> | 
                            Language: <code>{chunk.language}</code>
                        </span>
                        <div style="margin-top: 10px;">
                            <pre style="background-color: #0E131F; border: 1px solid #1E293B; border-radius: 6px; padding: 12px; margin: 0; max-height: 250px; overflow-y: auto;"><code>{chunk.content}</code></pre>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# ----------------- INSIGHTS TAB -----------------
with tab_insights:
    insights = st.session_state.insights
    file_tree = st.session_state.file_tree
    
    if insights:
        stats = insights.get("stats", {})
        arch = insights.get("architecture", {})
        
        # 1. Row of Metrics
        st.markdown("#### 📊 Repository Analytics Dashboard")
        
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        with m_col1:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 15px;">
                <div class="metric-lbl">Total Files</div>
                <div class="metric-val">{stats.get('total_files', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col2:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 15px;">
                <div class="metric-lbl">Supported Code Files</div>
                <div class="metric-val">{stats.get('supported_files', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col3:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 15px;">
                <div class="metric-lbl">Lines of Code</div>
                <div class="metric-val">{stats.get('total_lines_of_code', 0):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col4:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 15px;">
                <div class="metric-lbl">Functions</div>
                <div class="metric-val">{stats.get('number_of_functions', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col5:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 15px;">
                <div class="metric-lbl">Classes</div>
                <div class="metric-val">{stats.get('number_of_classes', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
            
        # 2. Main Row: Language breakdown vs Stack architecture
        c_col1, c_col2 = st.columns([1, 1])
        
        with c_col1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("🌐 Codebase Languages (Lines of Code)")
            
            languages = stats.get("languages", {})
            if languages:
                df_lang = pd.DataFrame([
                    {"Language": lang, "LOC": data["loc"], "Files": data["files"]}
                    for lang, data in languages.items()
                ])
                # Plotly donut chart
                fig = px.pie(
                    df_lang, 
                    names="Language", 
                    values="LOC", 
                    hole=0.45,
                    color_discrete_sequence=["#0284c7", "#0ea5e9", "#38bdf8", "#64748b", "#94a3b8"]
                )
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#f1f5f9',
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=280
                )
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No language data found.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with c_col2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("🏗️ Auto-Detected Tech Stack")
            
            categories = {
                "Backend Frameworks": "backend",
                "Frontend Frameworks": "frontend",
                "Databases": "database",
                "Authentication": "authentication",
                "API Protocol/Patterns": "api_patterns"
            }
            
            has_architecture = False
            for label, key in categories.items():
                items = arch.get(key, [])
                if items:
                    has_architecture = True
                    st.markdown(f"**{label}:**")
                    tags_html = "".join([f'<span class="tech-tag">{item}</span>' for item in items])
                    st.markdown(tags_html, unsafe_allow_html=True)
                    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)
                    
            if not has_architecture:
                st.info("No specific framework stacks or databases detected in config or import scripts.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        # 3. Third Row: File Tree vs Largest Files
        f_col1, f_col2 = st.columns([1, 1])
        
        with f_col1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("📁 Collapsible File Tree")
            if file_tree:
                tree_html = get_tree_html(file_tree)
                scrollable_tree = f"""
                <div style="max-height: 320px; overflow-y: auto; border: 1px solid rgba(0, 240, 255, 0.15); border-radius: 8px; padding: 12px; background-color: #05080E;">
                    {tree_html}
                </div>
                """
                st.markdown(scrollable_tree, unsafe_allow_html=True)
            else:
                st.info("No file tree available.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with f_col2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("📈 Largest Files (Lines of Code)")
            
            largest = stats.get("largest_files", [])
            if largest:
                df_largest = pd.DataFrame(largest)
                df_largest.columns = ["Relative File Path", "Lines of Code (LOC)", "Language"]
                st.dataframe(
                    df_largest, 
                    width="stretch",
                    hide_index=True
                )
            else:
                st.info("No files parsed.")
            st.markdown("</div>", unsafe_allow_html=True)
