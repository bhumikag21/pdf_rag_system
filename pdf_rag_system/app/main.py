import streamlit as st
import os
import sys
from typing import List

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from app.pdf_processor import PDFProcessor
from app.vector_store import VectorStore
from app.rag_engine import RAGEngine
from app.utils import (
    allowed_file, save_uploaded_file, clean_filename, 
    format_file_size, display_source_info, format_confidence_score,
    check_system_requirements, validate_api_key
)

# Configure Streamlit page
st.set_page_config(
    page_title=Config.PAGE_TITLE,
    page_icon=Config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []

def initialize_system():
    """Initialize the RAG system"""
    try:
        # Ensure directories exist
        Config.ensure_directories()

        # Initialize vector store
        if st.session_state.vector_store is None:
            st.session_state.vector_store = VectorStore(
                model_name=Config.EMBEDDING_MODEL,
                vector_db_path=Config.VECTOR_DB_PATH
            )

        # Initialize RAG engine
        if st.session_state.rag_engine is None:
            api_key = st.session_state.get('openai_api_key', Config.OPENAI_API_KEY)
            st.session_state.rag_engine = RAGEngine(
                vector_store=st.session_state.vector_store,
                api_key=api_key
            )

        return True
    except Exception as e:
        st.error(f"Error initializing system: {str(e)}")
        return False

def sidebar():
    """Create sidebar with configuration options"""
    st.sidebar.header("⚙️ Configuration")

    # API Key input
    api_key = st.sidebar.text_input(
        "OpenAI API Key (Optional)",
        type="password",
        help="Enter your OpenAI API key for better responses. Leave empty to use fallback method."
    )

    if api_key:
        if validate_api_key(api_key):
            st.session_state.openai_api_key = api_key
            st.sidebar.success("✅ Valid API key format")
        else:
            st.sidebar.error("❌ Invalid API key format")

    st.sidebar.divider()

    # System status
    st.sidebar.header("📊 System Status")

    if st.session_state.vector_store:
        stats = st.session_state.vector_store.get_stats()
        st.sidebar.metric("Total Documents", stats['total_documents'])
        st.sidebar.metric("Embedding Model", stats['model_name'])

    st.sidebar.divider()

    # Clear data button
    if st.sidebar.button("🗑️ Clear All Data", type="secondary"):
        if st.session_state.vector_store:
            st.session_state.vector_store.clear_index()
        st.session_state.uploaded_files = []
        st.session_state.chat_history = []
        st.experimental_rerun()

def upload_section():
    """File upload section"""
    st.header("📄 Upload PDF Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        help=f"Maximum file size: {format_file_size(Config.MAX_FILE_SIZE)}"
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file not in st.session_state.uploaded_files:
                # Check file size
                if uploaded_file.size > Config.MAX_FILE_SIZE:
                    st.error(f"File {uploaded_file.name} is too large. Maximum size: {format_file_size(Config.MAX_FILE_SIZE)}")
                    continue

                # Process the file
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        # Save uploaded file
                        file_path = save_uploaded_file(uploaded_file, Config.UPLOAD_FOLDER)

                        # Process PDF
                        processor = PDFProcessor(
                            chunk_size=Config.CHUNK_SIZE,
                            chunk_overlap=Config.CHUNK_OVERLAP
                        )
                        chunks = processor.process_pdf(file_path, uploaded_file.name)

                        # Add to vector store
                        st.session_state.vector_store.add_documents(chunks)

                        # Track uploaded file
                        st.session_state.uploaded_files.append(uploaded_file)

                        st.success(f"✅ Successfully processed {uploaded_file.name} ({len(chunks)} chunks)")

                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")

def chat_interface():
    """Chat interface for querying documents"""
    st.header("💬 Ask Questions")

    # Check if documents are available
    if not st.session_state.vector_store or st.session_state.vector_store.get_stats()['total_documents'] == 0:
        st.info("👆 Please upload some PDF documents first to start asking questions.")
        return

    # Display chat history
    if st.session_state.chat_history:
        st.subheader("Chat History")
        for i, (query, response) in enumerate(st.session_state.chat_history):
            with st.container():
                st.write(f"**Q{i+1}:** {query}")
                st.write(f"**A{i+1}:** {response['answer']}")

                if response.get('sources'):
                    with st.expander("View Sources"):
                        display_source_info(response['sources'])

                if 'confidence' in response:
                    st.write(f"**Confidence:** {format_confidence_score(response['confidence'])}")

                st.divider()

    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="What is this document about?",
        help="Ask any question about the uploaded PDF documents"
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        ask_button = st.button("🔍 Ask", type="primary")

    with col2:
        if st.button("🧹 Clear History"):
            st.session_state.chat_history = []
            st.experimental_rerun()

    if ask_button and query:
        with st.spinner("Searching for relevant information..."):
            try:
                response = st.session_state.rag_engine.answer_query(query)

                # Add to chat history
                st.session_state.chat_history.append((query, response))

                # Display response
                st.subheader("Response")
                st.write(response['answer'])

                # Display sources
                if response.get('sources'):
                    display_source_info(response['sources'])

                # Display confidence
                if 'confidence' in response:
                    st.write(f"**Confidence:** {format_confidence_score(response['confidence'])}")

                # Display context (optional, for debugging)
                if st.checkbox("Show retrieved context", key=f"context_{len(st.session_state.chat_history)}"):
                    with st.expander("Retrieved Context"):
                        st.text(response.get('context', 'No context available'))

            except Exception as e:
                st.error(f"Error processing query: {str(e)}")

def main():
    """Main application function"""
    st.title(f"{Config.PAGE_ICON} {Config.PAGE_TITLE}")
    st.markdown("Ask questions about your PDF documents using AI-powered search and retrieval.")

    # Check system requirements
    requirements = check_system_requirements()
    if not all(requirements.values()):
        st.error("System requirements not met. Please check the configuration.")
        return

    # Initialize system
    if not initialize_system():
        return

    # Create sidebar
    sidebar()

    # Main content
    tab1, tab2 = st.tabs(["📄 Upload & Query", "ℹ️ About"])

    with tab1:
        # Upload section
        upload_section()

        st.divider()

        # Chat interface
        chat_interface()

    with tab2:
        st.markdown("""
        ## About this Application

        This is a **PDF RAG (Retrieval Augmented Generation) System** that allows you to:

        - 📁 Upload multiple PDF documents
        - 🔍 Search through documents using natural language
        - 💬 Get AI-generated answers based on document content
        - 📊 View source references and confidence scores

        ### How it works:
        1. **Document Processing**: PDFs are parsed and split into chunks
        2. **Embedding Generation**: Text chunks are converted to vector embeddings
        3. **Vector Storage**: Embeddings are stored in a FAISS database
        4. **Query Processing**: Questions are converted to embeddings and matched
        5. **Answer Generation**: Relevant context is used to generate answers

        ### Technology Stack:
        - **Frontend**: Streamlit
        - **PDF Processing**: PyMuPDF
        - **Embeddings**: Sentence Transformers
        - **Vector Database**: FAISS
        - **Language Model**: OpenAI GPT (optional) with fallback

        ### Features:
        - ✅ Multiple PDF upload support
        - ✅ Intelligent text chunking
        - ✅ Semantic search
        - ✅ Source attribution
        - ✅ Confidence scoring
        - ✅ Chat history
        - ✅ Works without API keys (fallback mode)
        """
        )

if __name__ == "__main__":
    main()
