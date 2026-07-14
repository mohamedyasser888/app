# Modern LangChain 0.3+ imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from typing import List, Dict, Optional
import os
import uuid
import streamlit as st
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv()

@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the sentence-transformer model once and cache it across all sessions.
    Called lazily — only when the user uploads their first PDF, not at app startup.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

class RAGPipeline:
    def __init__(self, groq_api_key: Optional[str] = None):
        """Initialize the RAG pipeline with shared embeddings and LLM"""
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        # Embeddings are loaded lazily on first PDF upload — NOT here at init time.
        # This makes API key entry and app startup instant.
        self.embeddings = None
        
        # Initialize vector store & retriever
        self.vector_store = None
        self.retriever = None
        
        # Initialize LLM with supported model
        self.llm = ChatGroq(
            groq_api_key=self.groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1
        )
        
        # Store conversation histories per session
        self.conversation_histories: Dict[str, List[tuple]] = defaultdict(list)
        
        # Document metadata
        self.documents: List[dict] = []
        
        # Compile chains once during initialization
        self._init_chains()
        
    def _init_chains(self):
        """Compile prompts and LCEL chains once to avoid overhead during queries"""
        # 1. History-aware question contextualization prompt and chain
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, formulate a standalone question "
            "which can be understood without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        
        self.contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        self.contextualize_chain = (
            self.contextualize_q_prompt
            | self.llm
            | StrOutputParser()
        )
        
        # 2. Main Question Answering prompt and chain
        qa_system_prompt = """You are an expert document analyst that provides comprehensive, well-structured answers based on the provided context.

ANALYSIS INSTRUCTIONS:
1. Thoroughly analyze the provided context to extract all relevant information.
2. Organize information into logical sections and subsections when appropriate.
3. If the text lacks clear structure, create meaningful sections based on content themes.
4. Use clear headings, bullet points, and numbered lists to enhance readability.
5. Provide comprehensive coverage of the topic, not just brief answers.
6. Synthesize information from multiple sources when available.
7. Identify and highlight key concepts, definitions, and important details.
8. If the user greets you (e.g., "Hi", "Hello", "How are you?"), respond politely and invite them to ask questions about the documents.
9. If the user asks a general question unrelated to the documents or context, answer it using your general knowledge but clearly state that the answer is not derived from the uploaded documents.

FORMATTING REQUIREMENTS:
- Use markdown formatting (headers, bold, lists) for better structure.
- Create clear sections with ## or ### headers.
- Use bullet points for lists of related items.
- Use numbered lists for sequential information.
- Include relevant details and context in each section.

CITATION REQUIREMENTS:
- Always cite sources using format: [Source: filename, Page: X]
- Cite each piece of information to its specific source.
- When combining information from multiple pages, cite all relevant sources.
- Do not make up citations. If information is not in the context, do not cite a source.

Context:
{context}

Provide a detailed, well-structured answer with clear sections and comprehensive coverage."""

        self.qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        self.qa_chain = self.qa_prompt | self.llm | StrOutputParser()
        
    def process_pdf(self, pdf_path: str, original_filename: Optional[str] = None) -> str:
        """Load and process a PDF file"""
        # Lazy-load the embedding model on first use.
        # After the first call, get_embeddings() returns instantly from cache.
        if self.embeddings is None:
            self.embeddings = get_embeddings()

        # Load PDF
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        
        if not pages:
            raise ValueError("The uploaded PDF is empty or could not be read.")
        
        # Add source metadata to each page
        doc_id = str(uuid.uuid4())
        filename = original_filename or os.path.basename(pdf_path)
        for page in pages:
            page.metadata["doc_id"] = doc_id
            page.metadata["source"] = filename
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(pages)
        
        if not chunks:
            raise ValueError("No readable text found in the PDF. It might be scanned (image-only) or encrypted.")
        
        # Create or update vector store
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)
        
        # Update retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        # Store document metadata
        self.documents.append({
            "doc_id": doc_id,
            "filename": filename,
            "num_chunks": len(chunks)
        })
        
        return doc_id
    
    def has_documents(self) -> bool:
        """Check if any documents have been processed"""
        return self.vector_store is not None
    
    def query(self, question: str, session_id: Optional[str] = None) -> Dict:
        """Query the RAG pipeline with a question using precompiled LCEL chains"""
        if not self.retriever:
            raise ValueError("No documents loaded. Please upload a PDF first.")
        
        # Create or retrieve session ID
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        # Get conversation history for this session and limit to last 5 turns to reduce token cost and latency
        history = self.conversation_histories[session_id]
        max_history_turns = 5
        history = history[-max_history_turns:]
        
        # Convert history to LangChain message format
        chat_history = []
        for human_msg, ai_msg in history:
            chat_history.append(human_msg)
            chat_history.append(ai_msg)
        
        # If we have chat history, contextualize the question to be standalone
        if chat_history:
            contextualized_inputs = {
                "input": question,
                "chat_history": chat_history
            }
            contextualized_question = self.contextualize_chain.invoke(contextualized_inputs)
        else:
            contextualized_question = question
        
        # Retrieve relevant documents
        docs = self.retriever.invoke(contextualized_question)
        
        # Format documents
        def format_docs(docs_to_format):
            context_parts = []
            for doc in docs_to_format:
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", 0)
                # Convert 0-indexed PyPDFLoader page numbers to human-friendly 1-indexed numbers
                page_display = page + 1 if isinstance(page, int) else "Unknown"
                context_parts.append(f"[Source: {source}, Page: {page_display}]\n{doc.page_content}")
            return "\n\n".join(context_parts)
        
        formatted_context = format_docs(docs)
        
        # Execute QA chain
        retrieval_result = {
            "context": formatted_context,
            "input": question,
            "chat_history": chat_history
        }
        answer = self.qa_chain.invoke(retrieval_result)
        
        # Extract source chunks with 1-indexed page numbering
        sources = []
        for doc in docs:
            page = doc.metadata.get("page", 0)
            page_display = page + 1 if isinstance(page, int) else "Unknown"
            sources.append({
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "page": page_display,
                "doc_id": doc.metadata.get("doc_id", "Unknown")
            })
        
        # Store this interaction in the conversation history
        human_message = HumanMessage(content=question)
        ai_message = AIMessage(content=answer)
        self.conversation_histories[session_id].append((human_message, ai_message))
        
        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id
        }
    
    def clear(self):
        """Clear all documents and conversation histories"""
        self.vector_store = None
        self.retriever = None
        self.documents = []
        self.conversation_histories.clear()
