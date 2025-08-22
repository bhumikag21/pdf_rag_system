import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Any
import json
from .pdf_processor import DocumentChunk

class VectorStore:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', vector_db_path: str = 'data/embeddings'):
        self.model_name = model_name
        self.vector_db_path = vector_db_path
        self.embedding_model = None
        self.index = None
        self.documents = []
        self.metadata = []

        # Ensure the directory exists
        os.makedirs(vector_db_path, exist_ok=True)

        # Load existing index if it exists
        self.load_index()

    def _load_embedding_model(self):
        """Load the sentence transformer model"""
        if self.embedding_model is None:
            print(f"Loading embedding model: {self.model_name}")
            self.embedding_model = SentenceTransformer(self.model_name)
        return self.embedding_model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        model = self._load_embedding_model()
        embeddings = model.encode(texts, show_progress_bar=True)
        return embeddings

    def add_documents(self, chunks: List[DocumentChunk]):
        """Add document chunks to the vector store"""
        if not chunks:
            return

        print(f"Adding {len(chunks)} documents to vector store...")

        # Extract texts and metadata
        texts = [chunk.content for chunk in chunks]
        chunk_metadata = [chunk.metadata for chunk in chunks]

        # Generate embeddings
        embeddings = self.generate_embeddings(texts)

        # Initialize or update FAISS index
        if self.index is None:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)

        # Add to index
        self.index.add(embeddings.astype('float32'))

        # Store documents and metadata
        self.documents.extend(texts)
        self.metadata.extend(chunk_metadata)

        print(f"Added {len(chunks)} documents. Total documents: {len(self.documents)}")

        # Save the updated index
        self.save_index()

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        if self.index is None or len(self.documents) == 0:
            return []

        # Generate query embedding
        model = self._load_embedding_model()
        query_embedding = model.encode([query])

        # Normalize query embedding
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):  # Valid index
                results.append({
                    'content': self.documents[idx],
                    'metadata': self.metadata[idx],
                    'score': float(score)
                })

        return results

    def save_index(self):
        """Save the FAISS index and metadata to disk"""
        try:
            if self.index is not None:
                # Save FAISS index
                index_path = os.path.join(self.vector_db_path, 'faiss.index')
                faiss.write_index(self.index, index_path)

                # Save metadata and documents
                metadata_path = os.path.join(self.vector_db_path, 'metadata.pkl')
                with open(metadata_path, 'wb') as f:
                    pickle.dump({
                        'documents': self.documents,
                        'metadata': self.metadata,
                        'model_name': self.model_name
                    }, f)

                print(f"Index saved to {self.vector_db_path}")

        except Exception as e:
            print(f"Error saving index: {str(e)}")

    def load_index(self):
        """Load the FAISS index and metadata from disk"""
        try:
            index_path = os.path.join(self.vector_db_path, 'faiss.index')
            metadata_path = os.path.join(self.vector_db_path, 'metadata.pkl')

            if os.path.exists(index_path) and os.path.exists(metadata_path):
                # Load FAISS index
                self.index = faiss.read_index(index_path)

                # Load metadata and documents
                with open(metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data.get('documents', [])
                    self.metadata = data.get('metadata', [])
                    saved_model = data.get('model_name', self.model_name)

                    if saved_model != self.model_name:
                        print(f"Warning: Model mismatch. Saved: {saved_model}, Current: {self.model_name}")

                print(f"Loaded index with {len(self.documents)} documents")

        except Exception as e:
            print(f"Error loading index: {str(e)}")
            self.index = None
            self.documents = []
            self.metadata = []

    def clear_index(self):
        """Clear all data from the vector store"""
        self.index = None
        self.documents = []
        self.metadata = []

        # Remove saved files
        try:
            index_path = os.path.join(self.vector_db_path, 'faiss.index')
            metadata_path = os.path.join(self.vector_db_path, 'metadata.pkl')

            if os.path.exists(index_path):
                os.remove(index_path)
            if os.path.exists(metadata_path):
                os.remove(metadata_path)

            print("Vector store cleared")
        except Exception as e:
            print(f"Error clearing vector store: {str(e)}")

    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            'total_documents': len(self.documents),
            'model_name': self.model_name,
            'index_size': self.index.ntotal if self.index else 0
        }
