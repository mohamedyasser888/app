# Chat with PDF - RAG Application

A Streamlit web application that allows you to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG) with Groq API.

## Features

- **PDF Upload**: Upload one or multiple PDF files via sidebar
- **Text Extraction**: Uses PDFLoader to extract text from PDFs
- **Text Chunking**: Employs RecursiveCharacterTextSplitter for optimal chunking
- **Embeddings**: Generates embeddings using sentence-transformers
- **Vector Database**: Stores and retrieves chunks using FAISS
- **RAG with Groq**: Uses Groq's Llama3 model for intelligent question answering
- **Source Citations**: Provides citations with source document and page numbers
- **Conversation Memory**: Maintains conversation context across multiple questions
- **Modern UI**: Clean Streamlit interface with chat-style messaging

## Tech Stack

- **Framework**: Streamlit >= 1.40.0
- **LLM**: Groq API (Llama3-8b-8192)
- **LangChain**: >= 0.3.0 (modern LCEL chains)
- **Embeddings**: sentence-transformers >= 3.0.0 (all-MiniLM-L6-v2)
- **Vector Store**: FAISS >= 1.8.0
- **PDF Processing**: PyPDF >= 5.0.0
- **Python**: 3.12+

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your Groq API key in the `.env` file (already configured)

## Running the Application

Run the Streamlit application:
```bash
streamlit run app.py
```

Or using Python module:
```bash
python -m streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## Usage

1. Use the sidebar to upload PDF files
2. Wait for the documents to be processed (you'll see success messages)
3. Type your question in the chat input at the bottom
4. Press Enter or click to send
5. View the answer with source citations displayed below

## Migration to LangChain 0.3+

This project has been upgraded to use the latest LangChain 0.3+ APIs and Python 3.12 ecosystem.

### Key Changes:

**Imports Updated:**
- `langchain.text_splitter` → `langchain_text_splitters`
- `langchain.prompts` → `langchain_core.prompts`
- `langchain.memory` → Manual message history management
- `langchain.chains.ConversationalRetrievalChain` → LCEL chains (`create_retrieval_chain`, `create_history_aware_retriever`)

**Chain Architecture:**
- Replaced deprecated `ConversationalRetrievalChain` with modern LCEL (LangChain Expression Language) chains
- Uses `create_history_aware_retriever` for context-aware question reformulation
- Uses `create_retrieval_chain` and `create_stuff_documents_chain` for RAG pipeline
- Manual conversation history management using `HumanMessage` and `AIMessage` from `langchain_core.messages`

**Dependencies:**
- Added `langchain-core>=0.3.0` for core primitives
- Added `langchain-text-splitters>=0.3.0` for text splitting utilities
- All packages updated to latest stable versions compatible with Python 3.12

### Files Modified:
- `rag_pipeline.py` - Complete rewrite of query method using LCEL chains
- `requirements.txt` - Updated all package versions and added new dependencies
- `README.md` - This documentation update

### No Deprecated APIs:
All imports and APIs are now using the modern LangChain 0.3+ ecosystem. No deprecated patterns remain.

## Project Structure

```
.
├── app.py                  # Streamlit application
├── rag_pipeline.py         # RAG pipeline implementation (modernized)
├── requirements.txt        # Python dependencies (updated)
├── .env                    # Environment variables
└── README.md              # This file
```

## Deployment

This application is production-ready and can be deployed to:
- **Streamlit Community Cloud**: Simply connect your GitHub repository
- **Vercel**: Can be deployed with appropriate Streamlit configuration
- **Any platform supporting Python 3.12+**: Ensure all dependencies are installed
