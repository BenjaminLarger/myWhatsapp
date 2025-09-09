import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from .rag_document_service import get_rag_service, RAGDocumentService

@dataclass
class RetrievalResult:
    """Data class for retrieval results with enhanced metadata."""
    text: str
    score: float
    chunk_id: str
    source: str
    metadata: Dict[str, Any]
    distance: float

class SemanticRetriever:
    """
    Advanced semantic retrieval system for the Airbnb FAQ RAG pipeline.
    Handles query processing, context retrieval, and result ranking.
    """
    
    def __init__(self, 
                 default_n_results: int = 3,
                 default_score_threshold: float = 0.7,
                 max_context_length: int = 2000):
        """
        Initialize the semantic retriever.
        
        Args:
            default_n_results: Default number of results to retrieve
            default_score_threshold: Default minimum similarity score
            max_context_length: Maximum length of combined context
        """
        self.default_n_results = default_n_results
        self.default_score_threshold = default_score_threshold
        self.max_context_length = max_context_length
        
        # Get RAG service instance
        self.rag_service = get_rag_service()
        
        logging.info(f"SemanticRetriever initialized with n_results={default_n_results}, threshold={default_score_threshold}")
    
    def retrieve(self, 
                query: str, 
                n_results: Optional[int] = None,
                score_threshold: Optional[float] = None) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query string
            n_results: Number of results to retrieve (uses default if None)
            score_threshold: Minimum similarity score (uses default if None)
            
        Returns:
            List of RetrievalResult objects
        """
        # Use defaults if not specified
        n_results = n_results or self.default_n_results
        score_threshold = score_threshold or self.default_score_threshold
        
        try:
            # Get raw results from RAG service
            raw_results = self.rag_service.retrieve_relevant_context(
                query=query,
                n_results=n_results,
                score_threshold=score_threshold
            )
            
            # Convert to RetrievalResult objects
            retrieval_results = []
            for result in raw_results:
                retrieval_result = RetrievalResult(
                    text=result["text"],
                    score=result["score"],
                    chunk_id=result["id"],
                    source=result["metadata"].get("source", "unknown"),
                    metadata=result["metadata"],
                    distance=result["distance"]
                )
                retrieval_results.append(retrieval_result)
            
            logging.info(f"Retrieved {len(retrieval_results)} results for query: '{self._truncate_query(query)}'")
            return retrieval_results
            
        except Exception as e:
            logging.error(f"Error in semantic retrieval: {str(e)}")
            return []
    
    def retrieve_with_context_window(self, 
                                   query: str, 
                                   max_context_length: Optional[int] = None) -> Tuple[List[RetrievalResult], str]:
        """
        Retrieve documents and format them into a context window of specified length.
        
        Args:
            query: User query string
            max_context_length: Maximum length of context (uses default if None)
            
        Returns:
            Tuple of (retrieval_results, formatted_context_string)
        """
        max_length = max_context_length or self.max_context_length
        
        # Start with initial retrieval
        results = self.retrieve(query)
        
        if not results:
            return [], "No relevant context found."
        
        # Build context string within length limit
        context_parts = []
        current_length = 0
        used_results = []
        
        for result in results:
            # Estimate length including formatting
            context_part = f"[Score: {result.score:.2f}] {result.text}"
            part_length = len(context_part) + 10  # Add buffer for formatting
            
            if current_length + part_length <= max_length:
                context_parts.append(context_part)
                current_length += part_length
                used_results.append(result)
            else:
                # If we can't fit the whole chunk, try to fit a truncated version
                remaining_space = max_length - current_length - 10
                if remaining_space > 100:  # Only if we have reasonable space
                    truncated_text = result.text[:remaining_space] + "..."
                    truncated_part = f"[Score: {result.score:.2f}] {truncated_text}"
                    context_parts.append(truncated_part)
                    used_results.append(result)
                break
        
        formatted_context = "\n\n".join(context_parts)
        
        logging.info(f"Created context window: {len(used_results)} chunks, {len(formatted_context)} characters")
        return used_results, formatted_context
    
    def retrieve_best_match(self, query: str) -> Optional[RetrievalResult]:
        """
        Retrieve the single best matching document.
        
        Args:
            query: User query string
            
        Returns:
            Best matching RetrievalResult or None if no good match
        """
        results = self.retrieve(query, n_results=1)
        return results[0] if results else None
    
    def retrieve_by_topic(self, 
                         query: str, 
                         topic_keywords: List[str],
                         boost_factor: float = 1.2) -> List[RetrievalResult]:
        """
        Retrieve documents with boosting for specific topic keywords.
        
        Args:
            query: User query string
            topic_keywords: Keywords to boost in results
            boost_factor: Factor to boost scores for topic matches
            
        Returns:
            List of RetrievalResult objects with topic boosting applied
        """
        # Get initial results
        results = self.retrieve(query)
        
        # Apply topic boosting
        for result in results:
            text_lower = result.text.lower()
            keyword_matches = sum(1 for keyword in topic_keywords 
                                if keyword.lower() in text_lower)
            
            if keyword_matches > 0:
                # Boost score based on keyword matches
                boost = min(boost_factor * keyword_matches, 2.0)  # Cap boost
                result.score = min(result.score * boost, 1.0)  # Don't exceed 1.0
                
                # Update metadata to track boosting
                result.metadata["topic_boost"] = boost
                result.metadata["keyword_matches"] = keyword_matches
        
        # Re-sort by boosted scores
        results.sort(key=lambda x: x.score, reverse=True)
        
        logging.info(f"Applied topic boosting for keywords: {topic_keywords}")
        return results
    
    def check_retrieval_quality(self, query: str) -> Dict[str, Any]:
        """
        Assess the quality of retrieval for a given query.
        
        Args:
            query: User query string
            
        Returns:
            Dictionary with quality metrics
        """
        try:
            results = self.retrieve(query, n_results=5)  # Get more results for analysis
            
            if not results:
                return {
                    "quality": "poor",
                    "reason": "no_results",
                    "suggestion": "Try rephrasing your question or using different keywords"
                }
            
            # Analyze score distribution
            scores = [r.score for r in results]
            avg_score = sum(scores) / len(scores)
            max_score = max(scores)
            min_score = min(scores)
            
            # Determine quality based on scores
            if max_score > 0.85:
                quality = "excellent"
            elif max_score > 0.75:
                quality = "good"
            elif max_score > 0.65:
                quality = "fair"
            else:
                quality = "poor"
            
            return {
                "quality": quality,
                "max_score": max_score,
                "avg_score": avg_score,
                "min_score": min_score,
                "num_results": len(results),
                "score_distribution": scores
            }
            
        except Exception as e:
            return {
                "quality": "error",
                "error": str(e)
            }
    
    def _truncate_query(self, query: str, max_length: int = 50) -> str:
        """Truncate query string for logging purposes."""
        return query[:max_length] + "..." if len(query) > max_length else query

# Global retriever instance
_retriever_instance = None

def get_semantic_retriever() -> SemanticRetriever:
    """
    Get or create the global semantic retriever instance.
    
    Returns:
        SemanticRetriever instance
    """
    global _retriever_instance
    
    if _retriever_instance is None:
        _retriever_instance = SemanticRetriever()
    
    return _retriever_instance

def quick_retrieve(query: str, n_results: int = 3) -> str:
    """
    Quick retrieval function that returns formatted context string.
    
    Args:
        query: User query string
        n_results: Number of results to retrieve
        
    Returns:
        Formatted context string
    """
    retriever = get_semantic_retriever()
    _, context = retriever.retrieve_with_context_window(query)
    return context