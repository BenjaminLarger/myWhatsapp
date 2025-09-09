import logging
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

from .document_processor import DocumentProcessor, process_airbnb_faq
from .vector_store import VectorStore, initialize_airbnb_vector_store, setup_vector_store_from_chunks
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

class RAGDocumentService:
    """
    Main service for RAG document processing that orchestrates PDF processing,
    vector storage, and document retrieval for the Airbnb FAQ system.
    """
    
    def __init__(self, 
                 force_rebuild: bool = False,
                 embedding_model: str = "text-embedding-ada-002"):
        """
        Initialize the RAG Document Service.
        
        Args:
            force_rebuild: Whether to force rebuild of vector store
            embedding_model: OpenAI embedding model to use
        """
        self.embedding_model = embedding_model
        self.force_rebuild = force_rebuild
        
        # Initialize components
        self.document_processor = None
        self.vector_store = None
        self.embeddings = None
        
        # Initialize OpenAI embeddings for queries
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
            
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            api_key=api_key
        )
        
        logging.info("RAGDocumentService initialized")
        
        # Initialize and setup the system
        self._setup_system()
    
    def _setup_system(self):
        """Initialize the document processing and vector storage system."""
        try:
            # Initialize vector store
            self.vector_store = initialize_airbnb_vector_store()
            
            # Check if vector store needs to be populated
            collection_info = self.vector_store.get_collection_info()
            document_count = collection_info.get("document_count", 0)
            
            if document_count == 0 or self.force_rebuild:
                logging.info("Vector store empty or rebuild requested. Processing PDF...")
                self._process_and_store_documents()
            else:
                logging.info(f"Vector store already contains {document_count} documents")
                
        except Exception as e:
            logging.error(f"Error setting up RAG system: {str(e)}")
            raise Exception(f"RAG system setup failed: {str(e)}")
    
    def _process_and_store_documents(self):
        """Process the Airbnb FAQ PDF and store in vector database."""
        try:
            logging.info("Processing Airbnb FAQ PDF...")
            
            # Process the PDF
            chunks = process_airbnb_faq()
            
            if not chunks:
                raise ValueError("No chunks generated from PDF processing")
            
            # Store in vector database
            if self.force_rebuild:
                success = self.vector_store.rebuild_collection(chunks)
            else:
                success = self.vector_store.add_documents(chunks)
            
            if not success:
                raise Exception("Failed to store documents in vector database")
            
            logging.info(f"Successfully processed and stored {len(chunks)} document chunks")
            
        except Exception as e:
            logging.error(f"Error processing and storing documents: {str(e)}")
            raise Exception(f"Document processing failed: {str(e)}")
    
    def retrieve_relevant_context(self, 
                                query: str, 
                                n_results: int = 3,
                                score_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Retrieve relevant context for a user query using semantic search.
        
        Args:
            query: User query string
            n_results: Number of results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of relevant document chunks with metadata and scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # Perform similarity search
            results = self.vector_store.similarity_search(
                query_embedding=query_embedding,
                n_results=n_results,
                score_threshold=score_threshold
            )
            
            logging.info(f"Retrieved {len(results)} relevant chunks for query: '{query[:50]}...'")
            return results
            
        except Exception as e:
            logging.error(f"Error retrieving relevant context: {str(e)}")
            return []
    
    def get_context_string(self, 
                          query: str, 
                          n_results: int = 3,
                          score_threshold: float = 0.7) -> str:
        """
        Get formatted context string for RAG response generation.
        
        Args:
            query: User query string
            n_results: Number of results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            Formatted context string for prompt engineering
        """
        try:
            results = self.retrieve_relevant_context(query, n_results, score_threshold)
            
            if not results:
                return "No relevant context found in the Airbnb FAQ."
            
            # Format context
            context_parts = []
            for i, result in enumerate(results, 1):
                context_part = f"Context {i} (Score: {result['score']:.2f}):\n{result['text']}"
                context_parts.append(context_part)
            
            context_string = "\n\n".join(context_parts)
            
            logging.info(f"Generated context string with {len(results)} chunks ({len(context_string)} characters)")
            return context_string
            
        except Exception as e:
            logging.error(f"Error generating context string: {str(e)}")
            return f"Error retrieving context: {str(e)}"
    
    def check_system_status(self) -> Dict[str, Any]:
        """
        Check the status of the RAG system components.
        
        Returns:
            Dictionary with system status information
        """
        try:
            status = {
                "embedding_model": self.embedding_model,
                "vector_store_info": self.vector_store.get_collection_info(),
                "system_ready": True
            }
            
            # Check if vector store has documents
            doc_count = status["vector_store_info"].get("document_count", 0)
            if doc_count == 0:
                status["system_ready"] = False
                status["error"] = "Vector store is empty"
            
            return status
            
        except Exception as e:
            return {
                "system_ready": False,
                "error": str(e),
                "embedding_model": self.embedding_model
            }
    
    def rebuild_system(self) -> bool:
        """
        Force rebuild the entire RAG system.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logging.info("Force rebuilding RAG system...")
            self.force_rebuild = True
            self._process_and_store_documents()
            self.force_rebuild = False
            
            logging.info("RAG system rebuild completed successfully")
            return True
            
        except Exception as e:
            logging.error(f"Error rebuilding RAG system: {str(e)}")
            self.force_rebuild = False
            return False

# Global instance for easy access
_rag_service_instance = None

def get_rag_service(force_rebuild: bool = False) -> RAGDocumentService:
    """
    Get or create the global RAG service instance.
    
    Args:
        force_rebuild: Whether to force rebuild of vector store
        
    Returns:
        RAGDocumentService instance
    """
    global _rag_service_instance
    
    if _rag_service_instance is None or force_rebuild:
        _rag_service_instance = RAGDocumentService(force_rebuild=force_rebuild)
    
    return _rag_service_instance

def retrieve_context_for_query(query: str, 
                              n_results: int = 3,
                              score_threshold: float = 0.7) -> str:
    """
    Convenience function to retrieve formatted context for a query.
    
    Args:
        query: User query string
        n_results: Number of results to return
        score_threshold: Minimum similarity score threshold
        
    Returns:
        Formatted context string
    """
    service = get_rag_service()
    return service.get_context_string(query, n_results, score_threshold)