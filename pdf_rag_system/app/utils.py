import os
import hashlib
import time
from typing import List, Optional
import streamlit as st
from config import Config

def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def get_file_hash(file_path: str) -> str:
    """Generate hash for file to detect duplicates"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0B"

    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1

    return f"{size_bytes:.1f}{size_names[i]}"

def save_uploaded_file(uploaded_file, upload_folder: str) -> str:
    """Save uploaded file and return the file path"""
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)

    # Generate unique filename to avoid conflicts
    timestamp = str(int(time.time()))
    filename = f"{timestamp}_{uploaded_file.name}"
    file_path = os.path.join(upload_folder, filename)

    # Save file
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return file_path

def clean_filename(filename: str) -> str:
    """Clean filename for display purposes"""
    # Remove timestamp prefix if it exists
    if '_' in filename:
        parts = filename.split('_', 1)
        if parts[0].isdigit():
            return parts[1]
    return filename

def highlight_text(text: str, query: str) -> str:
    """Highlight query terms in text (basic implementation)"""
    if not query:
        return text

    query_terms = query.lower().split()
    result_text = text

    for term in query_terms:
        if len(term) > 2:  # Only highlight terms longer than 2 characters
            # Simple case-insensitive highlighting
            import re
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            result_text = pattern.sub(f'**{term}**', result_text)

    return result_text

def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to specified length with ellipsis"""
    if len(text) <= max_length:
        return text
    return text[:max_length].rsplit(' ', 1)[0] + "..."

def validate_api_key(api_key: str) -> bool:
    """Basic validation for API key format"""
    if not api_key:
        return False

    # Basic OpenAI API key validation (starts with sk-)
    if api_key.startswith('sk-') and len(api_key) > 20:
        return True

    return False

def display_source_info(sources: List[dict], max_sources: int = 3):
    """Display source information in Streamlit"""
    if not sources:
        st.info("No sources found")
        return

    st.subheader("📄 Sources")

    for i, source in enumerate(sources[:max_sources]):
        with st.expander(f"Source {i+1}: {clean_filename(source.get('source', 'Unknown'))}, Page {source.get('page_number', '?')}"):
            st.write(f"**Relevance Score:** {source.get('score', 0):.3f}")
            if 'chunk_id' in source:
                st.write(f"**Chunk ID:** {source['chunk_id']}")

def format_confidence_score(confidence: float) -> str:
    """Format confidence score with appropriate emoji"""
    if confidence >= 0.8:
        return f"🟢 High ({confidence:.1%})"
    elif confidence >= 0.6:
        return f"🟡 Medium ({confidence:.1%})"
    else:
        return f"🔴 Low ({confidence:.1%})"

def create_download_link(content: str, filename: str, link_text: str) -> str:
    """Create a download link for text content"""
    import base64

    b64 = base64.b64encode(content.encode()).decode()
    href = f'<a href="data:text/plain;base64,{b64}" download="{filename}">{link_text}</a>'
    return href

def check_system_requirements() -> dict:
    """Check if all system requirements are met"""
    requirements = {
        'directories': True,
        'models': True,
        'api_key': bool(Config.OPENAI_API_KEY)
    }

    # Check directories
    try:
        Config.ensure_directories()
    except Exception as e:
        requirements['directories'] = False
        st.error(f"Error creating directories: {str(e)}")

    return requirements
