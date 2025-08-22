#!/usr/bin/env python3
"""
Setup script for PDF RAG System
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    """Run a shell command and handle errors"""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        "data/uploads",
        "data/embeddings", 
        "data/sample_pdfs"
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

    print("✅ Directories created successfully")
    return True

def install_requirements():
    """Install Python requirements"""
    return run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python requirements"
    )

def setup_environment():
    """Setup environment file if it doesn't exist"""
    if not os.path.exists('.env'):
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            print("✅ Created .env file from template")
            print("📝 Please edit .env file to add your OpenAI API key (optional)")
        else:
            with open('.env', 'w') as f:
                f.write("# Add your environment variables here\n")
                f.write("OPENAI_API_KEY=\n")
            print("✅ Created empty .env file")
    else:
        print("✅ .env file already exists")
    return True

def main():
    """Main setup function"""
    print("🚀 Setting up PDF RAG System...")

    # Check Python version
    if not check_python_version():
        return False

    # Create directories
    if not create_directories():
        return False

    # Install requirements
    if not install_requirements():
        return False

    # Setup environment
    if not setup_environment():
        return False

    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Edit .env file to add your OpenAI API key (optional)")
    print("2. Run: python run.py")
    print("3. Open: http://localhost:8501")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
