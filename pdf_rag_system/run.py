#!/usr/bin/env python3
"""
PDF RAG System - Main Entry Point

This is the main entry point for the PDF RAG (Retrieval Augmented Generation) system.
Run this file to start the Streamlit web application.

Usage:
    python run.py

Or with Streamlit directly:
    streamlit run app/main.py
"""

import os
import sys
import streamlit.cli as stcli
from config import Config

def main():
    """Main function to run the Streamlit application"""

    # Ensure all required directories exist
    try:
        Config.ensure_directories()
        print("✅ Directory structure verified")
    except Exception as e:
        print(f"❌ Error creating directories: {e}")
        return 1

    # Check if we're running in development mode
    if len(sys.argv) > 1 and sys.argv[1] == "--dev":
        print("🚀 Starting in development mode...")
        # Add any development-specific configuration here

    # Set Streamlit configuration
    os.environ["STREAMLIT_THEME_BASE"] = "light"
    os.environ["STREAMLIT_SERVER_PORT"] = "8501"
    os.environ["STREAMLIT_SERVER_ADDRESS"] = "localhost"

    # Path to main app
    app_path = os.path.join(os.path.dirname(__file__), "app", "main.py")

    print(f"🌐 Starting PDF RAG System...")
    print(f"📁 App path: {app_path}")
    print(f"🔧 Config loaded: {Config.PAGE_TITLE}")
    print(f"📊 Embedding model: {Config.EMBEDDING_MODEL}")

    # Start Streamlit
    sys.argv = ["streamlit", "run", app_path, "--server.address", "localhost", "--server.port", "8501"]
    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
