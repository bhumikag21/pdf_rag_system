import openai
import os
from typing import List, Dict, Optional, Tuple
import tiktoken
from .vector_store import VectorStore
from config import Config

class RAGEngine:
    def __init__(self, vector_store: VectorStore, api_key: Optional[str] = None):
        self.vector_store = vector_store
        self.api_key = api_key or Config.OPENAI_API_KEY

        # Initialize OpenAI client if API key is available
        if self.api_key:
            openai.api_key = self.api_key

        # Initialize tokenizer for token counting
        try:
            self.tokenizer = tiktoken.encoding_for_model(Config.LLM_MODEL)
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        try:
            return len(self.tokenizer.encode(text))
        except:
            # Fallback: approximate token count
            return len(text.split()) * 1.3

    def retrieve_context(self, query: str, top_k: int = 5) -> Tuple[List[Dict], str]:
        """Retrieve relevant context for the query"""
        # Search for relevant documents
        results = self.vector_store.search(query, top_k=top_k)

        # Filter results by similarity threshold if needed
        filtered_results = [
            result for result in results 
            if result['score'] >= Config.SIMILARITY_THRESHOLD
        ]

        # If no results meet threshold, use all results but limit them
        if not filtered_results:
            filtered_results = results[:3]  # Use top 3 results

        # Combine contexts
        context_parts = []
        total_tokens = 0
        max_context_tokens = 3000  # Reserve tokens for prompt and response

        for i, result in enumerate(filtered_results):
            content = result['content']
            metadata = result['metadata']
            source_info = f"[Source: {metadata.get('source', 'Unknown')} - Page {metadata.get('page_number', 'Unknown')}]"

            context_part = f"Context {i+1}: {source_info}\n{content}\n"
            part_tokens = self.count_tokens(context_part)

            if total_tokens + part_tokens <= max_context_tokens:
                context_parts.append(context_part)
                total_tokens += part_tokens
            else:
                break

        combined_context = "\n".join(context_parts)
        return filtered_results, combined_context

    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using OpenAI API or fallback method"""
        if self.api_key:
            return self._generate_with_openai(query, context)
        else:
            return self._generate_fallback_answer(query, context)

    def _generate_with_openai(self, query: str, context: str) -> str:
        """Generate answer using OpenAI API"""
        try:
            prompt = f"""You are a helpful AI assistant that answers questions based on the provided context. 
Use only the information from the context to answer the question. If the answer is not in the context, say so.
Be accurate, concise, and helpful.

Context:
{context}

Question: {query}

Answer:"""

            response = openai.ChatCompletion.create(
                model=Config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error with OpenAI API: {str(e)}")
            return self._generate_fallback_answer(query, context)

    def _generate_fallback_answer(self, query: str, context: str) -> str:
        """Fallback method when OpenAI API is not available"""
        # Simple extractive approach - find the most relevant sentence
        sentences = context.split('.')
        query_words = set(query.lower().split())

        best_sentence = ""
        best_score = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_words = set(sentence.lower().split())
            score = len(query_words.intersection(sentence_words))

            if score > best_score:
                best_score = score
                best_sentence = sentence

        if best_sentence:
            return f"Based on the provided documents: {best_sentence}."
        else:
            return "I couldn't find relevant information to answer your question in the provided documents."

    def answer_query(self, query: str) -> Dict:
        """Main method to answer a query using RAG"""
        try:
            # Retrieve relevant context
            retrieved_docs, context = self.retrieve_context(query)

            if not context.strip():
                return {
                    'answer': "I couldn't find relevant information to answer your question in the uploaded documents.",
                    'sources': [],
                    'context': "",
                    'confidence': 0.0
                }

            # Generate answer
            answer = self.generate_answer(query, context)

            # Calculate confidence based on similarity scores
            confidence = 0.0
            if retrieved_docs:
                avg_score = sum(doc['score'] for doc in retrieved_docs) / len(retrieved_docs)
                confidence = min(avg_score, 1.0)

            # Extract source information
            sources = []
            for doc in retrieved_docs:
                metadata = doc['metadata']
                source_info = {
                    'source': metadata.get('source', 'Unknown'),
                    'page_number': metadata.get('page_number', 'Unknown'),
                    'score': doc['score'],
                    'chunk_id': metadata.get('chunk_id', '')
                }
                sources.append(source_info)

            return {
                'answer': answer,
                'sources': sources,
                'context': context,
                'confidence': confidence
            }

        except Exception as e:
            return {
                'answer': f"An error occurred while processing your query: {str(e)}",
                'sources': [],
                'context': "",
                'confidence': 0.0
            }

    def get_available_documents(self) -> List[Dict]:
        """Get list of available documents"""
        stats = self.vector_store.get_stats()
        unique_sources = set()

        for metadata in self.vector_store.metadata:
            if 'source' in metadata:
                unique_sources.add(metadata['source'])

        return {
            'total_documents': stats['total_documents'],
            'unique_sources': list(unique_sources),
            'model_name': stats['model_name']
        }
