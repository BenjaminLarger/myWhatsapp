import logging
import os
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()

class VectorStore:
    """
    Vector store service using ChromaDB for storing and retrieving document embeddings.
    Manages the Airbnb FAQ embeddings for semantic search.
    """
    
    def __init__(self, 
                 collection_name: str = "airbnb_faq",
                 persist_directory: str = None):
        """
        Initialize the vector store with ChromaDB.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database (default: data/vector_db)
        """
        self.collection_name = collection_name
        
        # Set default persist directory if not provided
        if persist_directory is None:
            project_root = Path(__file__).parent.parent.parent
            persist_directory = os.path.join(project_root, "data", "vector_db")
        
        self.persist_directory = persist_directory
        
        # Ensure persist directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        try:
            # Initialize ChromaDB client with persistence
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Airbnb FAQ embeddings for semantic search"}
            )
            
            logging.info(f"VectorStore initialized with collection '{self.collection_name}' at {self.persist_directory}")
            logging.info(f"Collection contains {self.collection.count()} documents")
            
        except Exception as e:
            logging.error(f"Failed to initialize VectorStore: {str(e)}")
            raise Exception(f"VectorStore initialization failed: {str(e)}")
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Add processed document chunks to the vector store.
        
        Args:
            chunks: List of chunks with embeddings and metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Prepare data for ChromaDB
            ids = []
            embeddings = []
            documents = []
            metadatas = []
            
            for chunk in chunks:
                # Create unique ID for each chunk
                chunk_id = f"chunk_{chunk.get('chunk_id', len(ids))}"
                ids.append(chunk_id)
                
                # Extract embedding
                if "embedding" not in chunk:
                    raise ValueError(f"Chunk {chunk_id} missing embedding")
                embeddings.append(chunk["embedding"])
                
                # Extract document text
                documents.append(chunk["text"])
                
                # Prepare metadata (exclude embedding to avoid duplication)
                metadata = {k: v for k, v in chunk.items() 
                           if k not in ["embedding", "text"]}
                metadatas.append(metadata)
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            logging.info(f"Successfully added {len(chunks)} documents to vector store")
            return True
            
        except Exception as e:
            logging.error(f"Error adding documents to vector store: {str(e)}")
            return False
    
    def similarity_search(self, 
                         query_embedding: List[float], 
                         n_results: int = 5,
                         score_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Perform similarity search using query embedding.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of similar documents with metadata and scores
        """
        try:
            # Query the collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            
            # Process results
            search_results = []
            
            if results["ids"] and results["ids"][0]:  # Check if results exist
                for i in range(len(results["ids"][0])):
                    # Calculate similarity score (ChromaDB returns distances)
                    # Convert distance to similarity (1 - normalized_distance)
                    distance = results["distances"][0][i]
                    similarity_score = 1 / (1 + distance)  # Convert distance to similarity
                    
                    # Apply score threshold
                    if similarity_score >= score_threshold:
                        result = {
                            "id": results["ids"][0][i],
                            "text": results["documents"][0][i],
                            "metadata": results["metadatas"][0][i],
                            "score": similarity_score,
                            "distance": distance
                        }
                        search_results.append(result)
            
            logging.info(f"Similarity search returned {len(search_results)} results above threshold {score_threshold}")
            return search_results
            
        except Exception as e:
            logging.error(f"Error in similarity search: {str(e)}")
            return []
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the vector store collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            
            # Get a sample document to check structure
            sample = None
            if count > 0:
                sample_result = self.collection.get(limit=1)
                if sample_result["ids"]:
                    sample = {
                        "id": sample_result["ids"][0],
                        "text_preview": sample_result["documents"][0][:100] + "..." if len(sample_result["documents"][0]) > 100 else sample_result["documents"][0],
                        "metadata": sample_result["metadatas"][0]
                    }
            
            info = {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
                "sample_document": sample
            }
            
            logging.info(f"Collection info: {count} documents in '{self.collection_name}'")
            return info
            
        except Exception as e:
            logging.error(f"Error getting collection info: {str(e)}")
            return {"error": str(e)}
    
    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get all IDs and delete them
            all_data = self.collection.get()
            if all_data["ids"]:
                self.collection.delete(ids=all_data["ids"])
                logging.info(f"Cleared {len(all_data['ids'])} documents from collection '{self.collection_name}'")
            else:
                logging.info(f"Collection '{self.collection_name}' is already empty")
            
            return True
            
        except Exception as e:
            logging.error(f"Error clearing collection: {str(e)}")
            return False
    
    def delete_collection(self) -> bool:
        """
        Delete the entire collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            logging.info(f"Deleted collection '{self.collection_name}'")
            return True
            
        except Exception as e:
            logging.error(f"Error deleting collection: {str(e)}")
            return False
    
    def rebuild_collection(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Clear and rebuild the collection with new documents.
        
        Args:
            chunks: List of chunks with embeddings and metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logging.info(f"Rebuilding collection '{self.collection_name}' with {len(chunks)} documents")
            
            # Clear existing documents
            if not self.clear_collection():
                return False
            
            # Add new documents
            if not self.add_documents(chunks):
                return False
            
            logging.info(f"Successfully rebuilt collection with {len(chunks)} documents")
            return True
            
        except Exception as e:
            logging.error(f"Error rebuilding collection: {str(e)}")
            return False

def initialize_airbnb_vector_store() -> VectorStore:
    """
    Convenience function to initialize the Airbnb FAQ vector store.
    
    Returns:
        Initialized VectorStore instance
    """
    return VectorStore(collection_name="airbnb_faq")

def setup_vector_store_from_chunks(chunks: List[Dict[str, Any]]) -> VectorStore:
    """
    Convenience function to set up vector store with processed chunks.
    
    Args:
        chunks: List of processed chunks with embeddings
        
    Returns:
        VectorStore instance with documents loaded
    """
    vector_store = initialize_airbnb_vector_store()
    
    if not vector_store.add_documents(chunks):
        raise Exception("Failed to add documents to vector store")
    
    return vector_store