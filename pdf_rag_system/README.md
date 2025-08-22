# PDF RAG System 📚

An AI-powered system that can read and understand PDF documents, and answer user queries based on the content of those PDFs using Retrieval Augmented Generation (RAG).

## 🚀 Features

- **📄 PDF Upload & Processing**: Upload multiple PDF files with intelligent text chunking
- **🔍 Semantic Search**: Find relevant information using natural language queries  
- **💬 AI-Powered Answers**: Get contextual answers using retrieval augmented generation
- **📊 Source Attribution**: View source documents and page numbers for answers
- **🎯 Confidence Scoring**: Get confidence scores for answer reliability
- **💾 Persistent Storage**: Uploaded documents are stored for future queries
- **🌐 Web Interface**: Clean, intuitive Streamlit-based web interface
- **🔧 Flexible Configuration**: Works with or without OpenAI API keys

## 🛠️ Technology Stack

### Backend
- **Python 3.8+**
- **Streamlit** - Web interface
- **PyMuPDF** - PDF text extraction
- **Sentence Transformers** - Text embeddings
- **FAISS** - Vector database for semantic search
- **OpenAI GPT** - Language model (optional, with fallback)

### AI/NLP Libraries
- `sentence-transformers` - For generating embeddings
- `faiss-cpu` - Vector similarity search
- `openai` - OpenAI API integration
- `tiktoken` - Token counting

## 📋 Requirements

- Python 3.8 or higher
- 4GB+ RAM (recommended for processing large PDFs)
- Internet connection (for downloading models on first run)
- OpenAI API key (optional, for best performance)

## ⚡ Quick Start

### 1. Clone the Repository
```bash
git clone <repository-url>
cd pdf_rag_system
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up Environment (Optional)
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key if you have one
```

### 4. Run the Application
```bash
python run.py
```

Or alternatively:
```bash
streamlit run app/main.py
```

### 5. Open Your Browser
Navigate to `http://localhost:8501` to access the application.

## 📖 Usage Guide

### Step 1: Upload PDFs
1. Click on the "Browse files" button in the upload section
2. Select one or more PDF files (max 50MB each)
3. Wait for the files to be processed and indexed

### Step 2: Ask Questions
1. Type your question in the text input field
2. Click "Ask" to get an AI-generated answer
3. View source references and confidence scores
4. Continue the conversation with follow-up questions

### Example Queries
- "What is the main topic of this document?"
- "Summarize the key findings in chapter 3"
- "What are the recommendations mentioned?"
- "Find information about [specific topic]"

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### Config Options
Edit `config.py` to customize:

```python
# Model configurations
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'  # Sentence transformer model
LLM_MODEL = 'gpt-3.5-turbo'            # OpenAI model

# Chunking parameters
CHUNK_SIZE = 500        # Characters per chunk
CHUNK_OVERLAP = 50      # Overlap between chunks

# Search parameters  
TOP_K = 5              # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.7  # Minimum similarity score
```

## 🐳 Docker Setup

### Build and Run with Docker
```bash
docker build -t pdf-rag-system .
docker run -p 8501:8501 pdf-rag-system
```

### Using Docker Compose
```bash
docker-compose up
```

## 📁 Project Structure

```
pdf_rag_system/
├── app/
│   ├── __init__.py
│   ├── main.py              # Main Streamlit application
│   ├── pdf_processor.py     # PDF text extraction and chunking
│   ├── vector_store.py      # FAISS vector database operations
│   ├── rag_engine.py        # RAG query processing
│   └── utils.py            # Utility functions
├── data/
│   ├── uploads/            # Uploaded PDF files
│   ├── embeddings/         # FAISS index and metadata
│   └── sample_pdfs/        # Sample documents
├── static/                 # Static web assets
├── templates/              # HTML templates
├── config.py              # Configuration settings
├── run.py                 # Application entry point
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── docker-compose.yml    # Docker Compose setup
├── README.md             # This file
└── .env.example          # Environment variables template
```

## 🔍 How It Works

### 1. Document Processing
- PDFs are parsed using PyMuPDF to extract text
- Text is intelligently chunked based on sentences and paragraphs
- Each chunk maintains metadata (source file, page number)

### 2. Embedding Generation
- Text chunks are converted to vector embeddings using Sentence Transformers
- Embeddings are stored in a FAISS vector database for fast similarity search

### 3. Query Processing
- User queries are converted to embeddings using the same model
- Similar chunks are retrieved using cosine similarity search
- Retrieved context is ranked by relevance score

### 4. Answer Generation
- **With OpenAI API**: Uses GPT models for high-quality responses
- **Without API**: Falls back to extractive summarization
- Responses include source attribution and confidence scores

## 🎯 API Integration

### OpenAI Setup
1. Get an API key from [OpenAI](https://platform.openai.com/api-keys)
2. Add it to your `.env` file or enter in the sidebar
3. The system will automatically use GPT for better responses

### Without API Keys
The system works without any API keys using:
- Local embedding models (Sentence Transformers)
- Extractive question answering as fallback
- All processing happens locally

## 🧪 Testing

### Manual Testing
1. Upload a sample PDF document
2. Try various types of questions:
   - Factual queries ("What is X?")
   - Summarization ("Summarize section Y")
   - Specific information ("Find details about Z")

### Sample Documents
Add test PDFs to `data/sample_pdfs/` for consistent testing.

## 🔧 Troubleshooting

### Common Issues

**"No module named 'app'" Error**
```bash
# Make sure you're running from the project root
cd pdf_rag_system
python run.py
```

**FAISS Installation Issues**
```bash
# Try installing FAISS CPU version specifically
pip install faiss-cpu --no-cache
```

**Memory Issues with Large PDFs**
- Reduce `CHUNK_SIZE` in config.py
- Process PDFs one at a time
- Ensure sufficient system RAM

**Slow Performance**
- Use smaller embedding models
- Reduce `TOP_K` parameter
- Consider using GPU-accelerated FAISS

## 🚀 Performance Tips

### For Better Speed
- Use GPU-enabled FAISS (`faiss-gpu`)
- Implement batch processing for multiple PDFs
- Cache embeddings to avoid recomputation

### For Better Accuracy
- Use larger, more sophisticated embedding models
- Fine-tune chunking parameters for your documents
- Implement query expansion techniques

## 🛡️ Security Notes

- Uploaded files are stored locally in `data/uploads/`
- API keys should be kept secure and not committed to version control
- Consider implementing file upload limits in production
- Validate PDF files before processing

## 📈 Future Enhancements

- [ ] Voice input support (speech-to-text)
- [ ] Multi-language document support
- [ ] Advanced chunking strategies
- [ ] Integration with more vector databases
- [ ] User authentication and session management
- [ ] Batch document processing
- [ ] Export conversation history
- [ ] Advanced search filters

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review existing issues in the repository
3. Create a new issue with detailed description
4. Include error logs and system information

## 🔗 Useful Links

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS Documentation](https://faiss.ai/)
- [OpenAI API Documentation](https://platform.openai.com/docs)

---

**Made with ❤️ for AI-powered document analysis**
