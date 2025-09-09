"""
RAG Service for WhatsApp Integration

This service replaces the OpenAI Assistant integration with our enhanced LangGraph RAG workflow.
Maintains compatibility with the existing WhatsApp message processing flow while providing
superior context retrieval and response generation capabilities.
"""

import logging
import shelve
import os
from datetime import datetime
from typing import Optional, Dict, Any

from .langgraph_workflow import get_langgraph_workflow
from .state_manager import get_state_manager
from .conversation_manager import get_conversation_manager


class WhatsAppRAGService:
    """
    WhatsApp RAG Service that integrates the enhanced LangGraph workflow
    with WhatsApp message processing. Maintains thread-like conversation
    persistence while leveraging the full RAG pipeline.
    """
    
    def __init__(self, threads_db_path: str = "threads_db"):
        """
        Initialize the WhatsApp RAG service.
        
        Args:
            threads_db_path: Path to the thread persistence database
        """
        self.threads_db_path = threads_db_path
        self.workflow = get_langgraph_workflow()
        self.state_manager = get_state_manager()
        self.conversation_manager = get_conversation_manager()
        
        # Ensure threads database exists
        self._initialize_threads_db()
        
        logging.info("WhatsAppRAGService initialized with LangGraph workflow")
    
    def _initialize_threads_db(self):
        """Initialize the threads database if it doesn't exist."""
        try:
            with shelve.open(self.threads_db_path, 'c') as shelf:
                # Just ensure the database can be opened/created
                pass
            logging.info(f"Thread database initialized at {self.threads_db_path}")
        except Exception as e:
            logging.error(f"Error initializing threads database: {str(e)}")
    
    def check_if_thread_exists(self, wa_id: str) -> Optional[str]:
        """
        Check if a conversation thread exists for the given WhatsApp ID.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            Thread ID if exists, None otherwise
        """
        try:
            with shelve.open(self.threads_db_path) as threads_shelf:
                return threads_shelf.get(wa_id, None)
        except Exception as e:
            logging.error(f"Error checking thread existence: {str(e)}")
            return None
    
    def store_thread(self, wa_id: str, thread_id: str):
        """
        Store a thread ID for a WhatsApp user.
        
        Args:
            wa_id: WhatsApp user ID
            thread_id: Thread identifier to store
        """
        try:
            with shelve.open(self.threads_db_path, writeback=True) as threads_shelf:
                threads_shelf[wa_id] = thread_id
            logging.info(f"Thread stored for {wa_id}: {thread_id}")
        except Exception as e:
            logging.error(f"Error storing thread: {str(e)}")
    
    def generate_response(self, message_body: str, wa_id: str, name: str) -> str:
        """
        Generate a response using the enhanced LangGraph RAG workflow.
        
        This method maintains compatibility with the existing WhatsApp integration
        while leveraging our advanced RAG capabilities.
        
        Args:
            message_body: User's message content
            wa_id: WhatsApp user ID
            name: User's display name
            
        Returns:
            Generated response string
        """
        try:
            # Log the incoming request
            logging.info(f"Generating RAG response for {name} (wa_id: {wa_id}): {message_body[:100]}...")
            
            # Check if thread exists (for backward compatibility)
            thread_id = self.check_if_thread_exists(wa_id)
            
            # If thread doesn't exist, create one
            if thread_id is None:
                logging.info(f"Creating new RAG conversation for {name} with wa_id {wa_id}")
                thread_id = f"rag_thread_{wa_id}_{int(datetime.now().timestamp())}"
                self.store_thread(wa_id, thread_id)
            else:
                logging.info(f"Continuing RAG conversation for {name} with wa_id {wa_id}")
            
            # Process message through the enhanced LangGraph workflow
            result = self.workflow.process_message(wa_id, name, message_body)
            
            if result.get("success"):
                response = result.get("response", "")
                
                # Log response metadata
                self._log_response_metadata(result, wa_id, name)
                
                # Process the response for WhatsApp format (already optimized in RAG generator)
                processed_response = self._process_for_whatsapp(response)
                
                logging.info(f"RAG response generated successfully for {wa_id}: {len(processed_response)} chars")
                return processed_response
                
            else:
                # Handle error case
                error = result.get("error", "Unknown error")
                logging.error(f"RAG workflow error for {wa_id}: {error}")
                return self._generate_fallback_response(name, error)
                
        except Exception as e:
            logging.error(f"Error in RAG response generation for {wa_id}: {str(e)}")
            return self._generate_error_response(name)
    
    def _log_response_metadata(self, result: Dict[str, Any], wa_id: str, name: str):
        """Log response metadata for monitoring and debugging."""
        try:
            metadata = result.get("response_metadata", {})
            context_score = result.get("context_score", 0.0)
            query_analysis = result.get("query_analysis", {})
            
            log_parts = [
                f"RAG Response for {name} ({wa_id}):",
                f"  - Response type: {metadata.get('type', 'unknown')}",
                f"  - Confidence score: {metadata.get('confidence_score', 0.0):.2f}",
                f"  - Context score: {context_score:.2f}",
                f"  - Query intent: {query_analysis.get('intent', 'unknown')}",
                f"  - Sources: {len(metadata.get('sources', []))}",
                f"  - Follow-ups: {len(result.get('follow_up_questions', []))}"
            ]
            
            logging.info("\n".join(log_parts))
            
        except Exception as e:
            logging.warning(f"Error logging response metadata: {str(e)}")
    
    def _process_for_whatsapp(self, response: str) -> str:
        """
        Additional WhatsApp processing if needed.
        
        The RAG generator already optimizes for WhatsApp, but we can add
        any additional processing here if required.
        
        Args:
            response: Generated response
            
        Returns:
            WhatsApp-optimized response
        """
        # The response is already optimized by the RAG generator,
        # but we can add any additional WhatsApp-specific processing here
        
        # Remove any remaining double asterisks (markdown bold)
        response = response.replace("**", "*")
        
        # Ensure response isn't too long (redundant check, but good to have)
        max_length = 1600
        if len(response) > max_length:
            response = response[:max_length-50] + "\n\n*Message truncated. Ask for more details!*"
        
        return response
    
    def _generate_fallback_response(self, name: str, error: str) -> str:
        """Generate a fallback response when the workflow fails."""
        return f"Hi {name}! I'm having some trouble processing your request right now. Could you please try rephrasing your question or ask me about check-in, WiFi, parking, or house rules?"
    
    def _generate_error_response(self, name: str) -> str:
        """Generate an error response when something goes wrong."""
        return f"Hi {name}! I'm experiencing technical difficulties at the moment. Please try again in a few moments, or feel free to contact the host directly if it's urgent."
    
    def get_conversation_status(self, wa_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current conversation status for a WhatsApp user.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            Conversation status information
        """
        try:
            return self.conversation_manager.get_conversation_status(wa_id)
        except Exception as e:
            logging.error(f"Error getting conversation status for {wa_id}: {str(e)}")
            return None
    
    def clear_conversation(self, wa_id: str) -> bool:
        """
        Clear the conversation history for a WhatsApp user.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Clear from threads database
            with shelve.open(self.threads_db_path, writeback=True) as threads_shelf:
                if wa_id in threads_shelf:
                    del threads_shelf[wa_id]
            
            # Clear from workflow memory
            success = self.workflow.clear_conversation(wa_id)
            
            logging.info(f"Conversation cleared for {wa_id}: {success}")
            return success
            
        except Exception as e:
            logging.error(f"Error clearing conversation for {wa_id}: {str(e)}")
            return False
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get system statistics and status information.
        
        Returns:
            Dictionary with system statistics
        """
        try:
            workflow_info = self.workflow.get_workflow_info()
            conversation_stats = self.conversation_manager.get_system_status()
            
            # Count active threads
            thread_count = 0
            try:
                with shelve.open(self.threads_db_path) as threads_shelf:
                    thread_count = len(threads_shelf)
            except:
                pass
            
            return {
                "service_type": "WhatsApp RAG Service",
                "workflow_info": workflow_info,
                "conversation_stats": conversation_stats,
                "active_threads": thread_count,
                "status": "active"
            }
            
        except Exception as e:
            logging.error(f"Error getting system stats: {str(e)}")
            return {
                "service_type": "WhatsApp RAG Service",
                "status": "error",
                "error": str(e)
            }


# Global service instance
_rag_service_instance = None

def get_whatsapp_rag_service() -> WhatsAppRAGService:
    """
    Get or create the global WhatsApp RAG service instance.
    
    Returns:
        WhatsAppRAGService instance
    """
    global _rag_service_instance
    
    if _rag_service_instance is None:
        _rag_service_instance = WhatsAppRAGService()
    
    return _rag_service_instance


# Compatibility functions that maintain the same interface as openai_service.py
def check_if_thread_exists(wa_id: str) -> Optional[str]:
    """
    Compatibility function for existing code.
    Check if a thread exists for the given WhatsApp ID.
    """
    service = get_whatsapp_rag_service()
    return service.check_if_thread_exists(wa_id)


def store_thread(wa_id: str, thread_id: str):
    """
    Compatibility function for existing code.
    Store a thread ID for a WhatsApp user.
    """
    service = get_whatsapp_rag_service()
    service.store_thread(wa_id, thread_id)


def generate_response(message_body: str, wa_id: str, name: str) -> str:
    """
    Compatibility function that replaces the OpenAI Assistant integration.
    
    This function maintains the exact same interface as the original
    openai_service.generate_response() function, but uses our enhanced
    LangGraph RAG workflow instead.
    
    Args:
        message_body: User's message content
        wa_id: WhatsApp user ID  
        name: User's display name
        
    Returns:
        Generated response string
    """
    service = get_whatsapp_rag_service()
    return service.generate_response(message_body, wa_id, name)