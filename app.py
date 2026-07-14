import streamlit as st
import os
import tempfile
import uuid
import hashlib
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Chat with PDF - RAG Application",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and modern dark-mode card styling
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Main container card */
    .main-container {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 1.25rem;
        padding: 2.25rem;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Header typography styling */
    h1, h2, h3 {
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Custom Styling for Streamlit's native chat messages */
    div[data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 1rem !important;
        padding: 1.25rem !important;
        margin-bottom: 1.25rem !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15) !important;
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stChatMessage"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25) !important;
        border-color: rgba(255, 255, 255, 0.15) !important;
    }
    
    /* Source citations cards */
    .source-card {
        background: rgba(245, 158, 11, 0.08) !important;
        border-left: 4px solid #f59e0b !important;
        border-right: 1px solid rgba(245, 158, 11, 0.15) !important;
        border-top: 1px solid rgba(245, 158, 11, 0.15) !important;
        border-bottom: 1px solid rgba(245, 158, 11, 0.15) !important;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-top: 0.75rem;
        color: #fef3c7;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    /* Custom sidebar elements */
    .doc-badge {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 0.5rem;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Button optimizations */
    .stButton>button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 0.5rem !important;
        padding: 0.6rem 1.2rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.45) !important;
    }
    .stButton>button:active {
        transform: translateY(0) !important;
    }
    </style>
""", unsafe_allow_html=True)

# Header Section
st.markdown("""
<div class='main-container'>
    <h1 style='text-align: center; margin-bottom: 0.5rem;'>📄 Chat with PDF</h1>
    <p style='text-align: center; color: #94a3b8; margin-top: 0;'>
        Upload PDF documents and ask questions about their content using a high-performance RAG pipeline powered by Groq and Llama 3.3.
    </p>
</div>
""", unsafe_allow_html=True)

# Initialize Session States
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'documents' not in st.session_state:
    st.session_state.documents = []

if 'processed_file_hashes' not in st.session_state:
    st.session_state.processed_file_hashes = set()

# ── API Key Resolution ─────────────────────────────────────────────────────
# Priority order:
#   1. Streamlit Cloud Secrets  (st.secrets["GROQ_API_KEY"])  ← cloud deployment
#   2. Local .env file          (os.getenv("GROQ_API_KEY"))   ← local development
#   3. Sidebar manual input                                    ← fallback for users
api_key = None

# 1. Check Streamlit Cloud secrets first
try:
    secret_val = st.secrets.get("GROQ_API_KEY", "")
    if secret_val and secret_val.strip() not in ("", "your_groq_api_key_here"):
        api_key = secret_val.strip()
except Exception:
    pass  # st.secrets not available locally — that's fine

# 2. Fall back to local .env
if not api_key:
    env_val = os.getenv("GROQ_API_KEY", "")
    if env_val and env_val.strip() not in ("", "your_groq_api_key_here"):
        api_key = env_val.strip()

with st.sidebar:
    st.markdown("### 🔑 API Configuration")
    if not api_key:
        api_key_input = st.text_input(
            "Enter Groq API Key",
            type="password",
            help="Get your key from the Groq console",
            placeholder="gsk_..."
        )
        st.markdown("[👉 **Get a free Groq API Key here**](https://console.groq.com/keys)", unsafe_allow_html=True)
        # 3. Use what the user typed
        if api_key_input and api_key_input.strip().startswith("gsk_"):
            api_key = api_key_input.strip()
        elif api_key_input:
            st.sidebar.warning("⚠️ That doesn't look like a valid Groq key. It should start with `gsk_`.")
    else:
        st.success("✅ Groq API Key Loaded")

# Graceful halt if still no key
if not api_key:
    st.warning("⚠️ **Groq API Key Required**: Please enter a valid key in the sidebar to start.")
    st.info("💡 You can get a **free** API key directly from the [Groq Console Keys Page](https://console.groq.com/keys).")
    st.stop()


# Initialize/update RAG Pipeline session-state
if 'rag_pipeline' not in st.session_state or st.session_state.get('rag_pipeline_key') != api_key:
    try:
        st.session_state.rag_pipeline = RAGPipeline(groq_api_key=api_key)
        st.session_state.rag_pipeline_key = api_key
    except Exception as e:
        st.sidebar.error(f"❌ Failed to initialize RAG pipeline: {str(e)}")
        st.stop()

# Sidebar for Document Management
with st.sidebar:
    st.markdown("---")
    st.markdown("### 📁 Document Management")
    
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDF files to analyze",
        label_visibility="visible"
    )
    
    # Process uploaded files dynamically & avoid duplicates using hashes
    if uploaded_files:
        new_files = []
        for file in uploaded_files:
            file_bytes = file.getvalue()
            file_hash = hashlib.md5(file_bytes).hexdigest()
            if file_hash not in st.session_state.processed_file_hashes:
                new_files.append((file, file_hash, file_bytes))
        
        if new_files:
            is_first_upload = len(st.session_state.processed_file_hashes) == 0
            spinner_msg = (
                "⏳ Setting up AI model for the first time & processing PDF... (only slow once!)"
                if is_first_upload else
                "📄 Processing PDF..."
            )
            with st.spinner(spinner_msg):
                for file, file_hash, file_bytes in new_files:
                    temp_path = None
                    try:
                        # Create unique temp file path to prevent collision
                        unique_id = uuid.uuid4().hex
                        temp_dir = tempfile.gettempdir()
                        temp_path = os.path.join(temp_dir, f"temp_{unique_id}.pdf")
                        
                        with open(temp_path, "wb") as f:
                            f.write(file_bytes)
                        
                        # Process with RAG pipeline (pass original filename for UI citations)
                        doc_id = st.session_state.rag_pipeline.process_pdf(
                            temp_path,
                            original_filename=file.name
                        )
                        
                        # Add to documents list
                        st.session_state.documents.append({
                            "filename": file.name,
                            "doc_id": doc_id
                        })
                        
                        # Mark hash as processed
                        st.session_state.processed_file_hashes.add(file_hash)
                        st.success(f"✅ {file.name} processed successfully")
                    except Exception as e:
                        st.error(f"❌ Error processing {file.name}: {str(e)}")
                    finally:
                        # Clean up temp file securely
                        if temp_path and os.path.exists(temp_path):
                            try:
                                os.remove(temp_path)
                            except Exception:
                                pass
    
    # Display uploaded documents
    if st.session_state.documents:
        st.markdown("### 📚 Uploaded Documents")
        for idx, doc in enumerate(st.session_state.documents, 1):
            st.markdown(f"""
                <div class="doc-badge">
                    <span>📄</span>
                    <span style="font-size: 0.9rem; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                        {doc['filename']}
                    </span>
                </div>
            """, unsafe_allow_html=True)
        st.markdown(f"**Total:** {len(st.session_state.documents)} document(s)")
    
    # Clear all button
    st.markdown("---")
    if st.button("🗑️ Clear All Documents", use_container_width=True, type="secondary"):
        st.session_state.rag_pipeline.clear()
        st.session_state.documents = []
        st.session_state.messages = []
        st.session_state.processed_file_hashes.clear()
        if "session_id" in st.session_state:
            del st.session_state.session_id
        st.success("All documents cleared successfully!")
        st.rerun()
    
    # Session Stats
    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    st.metric("Messages", len(st.session_state.messages))

# Main chat interface layout
st.markdown("<div class='main-container'>", unsafe_allow_html=True)
st.markdown("### 💬 Chat")
st.markdown("---")

# Display historical chat messages
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display sources with custom styled card inside expander
            if "sources" in message and message["sources"]:
                with st.expander(f"📚 View {len(message['sources'])} Source(s)", expanded=False):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"""
                            <div class="source-card">
                                <strong>📄 Source {idx}: {source['source']} - Page {source['page']}</strong><br>
                                <small style='opacity: 0.95;'>{source['content']}</small>
                            </div>
                        """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div style='text-align: center; padding: 3rem; color: #64748b;'>
        <h3>👋 Welcome!</h3>
        <p>Upload one or more PDF documents in the sidebar to begin.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# Chat input with better styling
if prompt := st.chat_input("💬 Ask a question about your documents...", key="chat_input"):
    # Check if documents are loaded
    if not st.session_state.rag_pipeline.has_documents():
        st.error("⚠️ Please upload a PDF document first before asking questions.")
    else:
        # 1. Append user message to state
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # 2. Render user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # 3. Query LLM and display response inside a chat message
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.rag_pipeline.query(
                        prompt,
                        st.session_state.get("session_id")
                    )
                    # Update session ID
                    st.session_state.session_id = result["session_id"]
                    
                    st.markdown(result["answer"])
                    
                    # Display sources immediately
                    if result["sources"]:
                        with st.expander(f"📚 View {len(result['sources'])} Source(s)", expanded=False):
                            for idx, source in enumerate(result["sources"], 1):
                                st.markdown(f"""
                                    <div class="source-card">
                                        <strong>📄 Source {idx}: {source['source']} - Page {source['page']}</strong><br>
                                        <small style='opacity: 0.95;'>{source['content']}</small>
                                    </div>
                                """, unsafe_allow_html=True)
                    
                    # Append AI response to state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Error: {str(e)}"
                    })
                    
        # 4. Rerun to cleanly sync the layout and history
        st.rerun()

# Footer
st.markdown("""
<div style='
    text-align: center;
    padding: 2rem 1rem 1.5rem;
    margin-top: 1rem;
    border-top: 1px solid rgba(255,255,255,0.06);
'>
    <small style='color: #475569;'>⚡ Built with Streamlit · LangChain · FAISS · Groq API · Llama 3.3 70B</small>
    <br><br>
    <span style='
        display: inline-block;
        background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(168,85,247,0.15));
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 2rem;
        padding: 0.4rem 1.25rem;
        font-size: 0.82rem;
        color: #a5b4fc;
        letter-spacing: 0.03em;
    '>
        ✦ Made with ❤️ by <strong style="color: #c4b5fd;">Mohamed Yasser</strong>
    </span>
</div>
""", unsafe_allow_html=True)
