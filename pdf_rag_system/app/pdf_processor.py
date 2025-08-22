import fitz  # PyMuPDF
import re
from typing import List, Dict, Tuple
from dataclasses import dataclass
import hashlib

@dataclass
class DocumentChunk:
    content: str
    metadata: Dict
    chunk_id: str

class PDFProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF with metadata"""
        try:
            doc = fitz.open(pdf_path)
            pages_data = []

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()

                # Clean the text
                text = self._clean_text(text)

                if text.strip():  # Only add non-empty pages
                    pages_data.append({
                        'page_number': page_num + 1,
                        'content': text,
                        'source': pdf_path
                    })

            doc.close()
            return pages_data

        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")

    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove special characters that might interfere with processing
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def chunk_text(self, pages_data: List[Dict], filename: str) -> List[DocumentChunk]:
        """Split text into chunks with overlap"""
        chunks = []
        chunk_counter = 0

        for page_data in pages_data:
            text = page_data['content']
            page_num = page_data['page_number']

            # Split text into sentences for better chunking
            sentences = self._split_into_sentences(text)

            current_chunk = ""
            current_length = 0

            for sentence in sentences:
                sentence_length = len(sentence)

                # If adding this sentence exceeds chunk size, save current chunk
                if current_length + sentence_length > self.chunk_size and current_chunk:
                    chunk_id = self._generate_chunk_id(filename, chunk_counter)

                    chunks.append(DocumentChunk(
                        content=current_chunk.strip(),
                        metadata={
                            'source': filename,
                            'page_number': page_num,
                            'chunk_id': chunk_id,
                            'chunk_index': chunk_counter
                        },
                        chunk_id=chunk_id
                    ))

                    chunk_counter += 1

                    # Start new chunk with overlap
                    if self.chunk_overlap > 0:
                        overlap_text = self._get_overlap_text(current_chunk, self.chunk_overlap)
                        current_chunk = overlap_text + " " + sentence
                        current_length = len(current_chunk)
                    else:
                        current_chunk = sentence
                        current_length = sentence_length
                else:
                    current_chunk += " " + sentence if current_chunk else sentence
                    current_length += sentence_length

            # Add remaining text as final chunk
            if current_chunk.strip():
                chunk_id = self._generate_chunk_id(filename, chunk_counter)
                chunks.append(DocumentChunk(
                    content=current_chunk.strip(),
                    metadata={
                        'source': filename,
                        'page_number': page_num,
                        'chunk_id': chunk_id,
                        'chunk_index': chunk_counter
                    },
                    chunk_id=chunk_id
                ))

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting - can be improved with NLTK
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_overlap_text(self, text: str, overlap_size: int) -> str:
        """Get the last overlap_size characters for chunk overlap"""
        if len(text) <= overlap_size:
            return text
        return text[-overlap_size:]

    def _generate_chunk_id(self, filename: str, chunk_index: int) -> str:
        """Generate unique chunk ID"""
        content = f"{filename}_{chunk_index}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def process_pdf(self, pdf_path: str, filename: str) -> List[DocumentChunk]:
        """Main method to process a PDF file"""
        # Extract text from PDF
        pages_data = self.extract_text_from_pdf(pdf_path)

        # Chunk the text
        chunks = self.chunk_text(pages_data, filename)

        return chunks
