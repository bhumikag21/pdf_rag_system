import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # OpenAI API Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')

    # File paths
    UPLOAD_FOLDER = 'data/uploads'
    EMBEDDINGS_FOLDER = 'data/embeddings'
    VECTOR_DB_PATH = 'data/embeddings/faiss_index'

    # Model configurations
    EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    LLM_MODEL = 'gpt-3.5-turbo'

    # Chunking parameters
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50

    # Search parameters
    TOP_K = 5
    SIMILARITY_THRESHOLD = 0.7

    # Streamlit configuration
    PAGE_TITLE = "PDF RAG System"
    PAGE_ICON = "📚"

    # Maximum file size (in bytes)
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

    # Allowed file extensions
    ALLOWED_EXTENSIONS = {'pdf'}

    @staticmethod
    def ensure_directories():
        """Ensure all required directories exist"""
        directories = [
            Config.UPLOAD_FOLDER,
            Config.EMBEDDINGS_FOLDER,
            'data/sample_pdfs'
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
