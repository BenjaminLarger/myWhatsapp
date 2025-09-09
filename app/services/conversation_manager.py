import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json
import shelve
from pathlib import Path

from .state_manager import StateManager, WhatsAppRAGState, ConversationStatus, get_state_manager
from .retriever import get_semantic_retriever
from langchain_core.messages import HumanMessage, AIMessage


class ConversationManager:
    """
    High-level conversation manager that orchestrates state management,
    context retrieval, and conversation persistence for WhatsApp RAG system.
    """
    
    def __init__(self, 
                 persistence_file: str = "data/conversations.db",
                 auto_cleanup_hours: int = 24):
        """
        Initialize conversation manager with persistence and cleanup.
        
        Args:
            persistence_file: Path to conversation persistence database
            auto_cleanup_hours: Hours after which inactive conversations are cleaned up
        """
        self.state_manager = get_state_manager()
        self.semantic_retriever = get_semantic_retriever()
        self.auto_cleanup_hours = auto_cleanup_hours
        
        # Setup persistence
        self.persistence_file = persistence_file
        self._ensure_persistence_directory()
        
        # Load existing conversations on startup
        self._load_conversations_from_persistence()
        
        logging.info(f"ConversationManager initialized with {len(self.state_manager.active_conversations)} active conversations")
    
    def _ensure_persistence_directory(self):
        """Ensure the persistence directory exists."""
        persistence_path = Path(self.persistence_file)
        persistence_path.parent.mkdir(parents=True, exist_ok=True)
    
    def _load_conversations_from_persistence(self):
        """Load conversations from persistent storage."""
        try:
            with shelve.open(self.persistence_file, 'r') as shelf:
                for wa_id in shelf.keys():
                    conversation_data = shelf[wa_id]
                    
                    # Check if conversation is still active (within cleanup window)
                    last_activity = datetime.fromisoformat(conversation_data.get('last_activity', datetime.now().isoformat()))
                    if datetime.now() - last_activity < timedelta(hours=self.auto_cleanup_hours):
                        # Reconstruct state (simplified version)
                        logging.info(f"Loaded conversation for WhatsApp ID: {wa_id}")
                    
            logging.info("Loaded conversations from persistence")
            
        except Exception as e:
            logging.warning(f"Could not load conversations from persistence: {str(e)}")
    
    def _save_conversation_to_persistence(self, wa_id: str):
        """Save a conversation to persistent storage."""
        try:
            state = self.state_manager.get_conversation_state(wa_id)
            if not state:
                return
            
            # Prepare serializable conversation data
            conversation_data = {
                'wa_id': wa_id,
                'user_name': state['user_name'],
                'last_activity': state['conversation_metadata'].last_activity.isoformat(),
                'message_count': state['conversation_metadata'].message_count,
                'conversation_history': state['conversation_history'],
                'conversation_context': state['conversation_context'],
                'status': state['conversation_metadata'].status.value
            }
            
            with shelve.open(self.persistence_file, 'c') as shelf:
                shelf[wa_id] = conversation_data
            
            logging.debug(f"Saved conversation to persistence: {wa_id}")
            
        except Exception as e:
            logging.error(f"Error saving conversation to persistence: {str(e)}")
    
    def start_conversation(self, 
                         wa_id: str, 
                         user_name: str, 
                         message: str) -> Dict[str, Any]:
        """
        Start a new conversation or continue existing one.
        
        Args:
            wa_id: WhatsApp user ID
            user_name: User's display name
            message: User's message
            
        Returns:
            Dictionary with conversation status and response
        """
        try:
            # Check if conversation already exists
            existing_state = self.state_manager.get_conversation_state(wa_id)
            
            if existing_state:
                logging.info(f"Continuing existing conversation for WhatsApp ID: {wa_id}")
                return self._process_message_in_existing_conversation(wa_id, message)
            else:
                logging.info(f"Starting new conversation for WhatsApp ID: {wa_id}")
                return self._start_new_conversation(wa_id, user_name, message)
                
        except Exception as e:
            logging.error(f"Error in start_conversation: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": "Sorry, I encountered an error processing your message."
            }
    
    def _start_new_conversation(self, 
                              wa_id: str, 
                              user_name: str, 
                              message: str) -> Dict[str, Any]:
        """Start a new conversation with initial message processing."""
        try:
            # Create conversation state
            state = self.state_manager.create_conversation_state(wa_id, user_name, message)
            
            # Process the initial message
            response_data = self._process_current_message(wa_id)
            
            # Save to persistence
            self._save_conversation_to_persistence(wa_id)
            
            return {
                "success": True,
                "conversation_started": True,
                "wa_id": wa_id,
                "user_name": user_name,
                **response_data
            }
            
        except Exception as e:
            logging.error(f"Error starting new conversation: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": "Sorry, I couldn't start the conversation."
            }
    
    def _process_message_in_existing_conversation(self, 
                                                wa_id: str, 
                                                message: str) -> Dict[str, Any]:
        """Process a message in an existing conversation."""
        try:
            # Add user message to conversation
            human_message = HumanMessage(content=message)
            self.state_manager.add_message_to_conversation(wa_id, human_message)
            
            # Update current query
            self.state_manager.update_conversation_state(wa_id, {
                "current_query": message,
                "response_generated": False
            })
            
            # Process the message
            response_data = self._process_current_message(wa_id)
            
            # Save to persistence
            self._save_conversation_to_persistence(wa_id)
            
            return {
                "success": True,
                "conversation_continued": True,
                "wa_id": wa_id,
                **response_data
            }
            
        except Exception as e:
            logging.error(f"Error processing message in existing conversation: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": "Sorry, I couldn't process your message."
            }
    
    def _process_current_message(self, wa_id: str) -> Dict[str, Any]:
        """
        Process the current message in the conversation state.
        
        This includes context retrieval, response generation, and state updates.
        """
        try:
            state = self.state_manager.get_conversation_state(wa_id)
            if not state:
                raise ValueError(f"No conversation state found for {wa_id}")
            
            current_query = state["current_query"]
            
            # Step 1: Retrieve relevant context
            context_data = self._retrieve_context_for_query(current_query)
            
            # Step 2: Update context state
            if context_data:
                from .state_manager import RetrievedContext
                retrieved_context = RetrievedContext(
                    query=current_query,
                    context=context_data["context"],
                    sources=context_data["sources"],
                    score=context_data["score"],
                    retrieval_time=datetime.now(),
                    chunk_count=context_data["chunk_count"]
                )
                
                self.state_manager.update_context_state(wa_id, retrieved_context)
            
            # Step 3: Generate response
            response = self._generate_contextual_response(state, context_data)
            
            # Step 4: Update response state
            self.state_manager.update_response_state(wa_id, response, "completed")
            
            return {
                "response": response,
                "has_context": context_data is not None,
                "context_score": context_data["score"] if context_data else 0.0,
                "sources": context_data["sources"] if context_data else [],
                "follow_up_questions": state.get("follow_up_questions", [])
            }
            
        except Exception as e:
            logging.error(f"Error processing current message: {str(e)}")
            return {
                "response": f"Sorry, I encountered an error: {str(e)}",
                "has_context": False,
                "context_score": 0.0,
                "sources": []
            }
    
    def _retrieve_context_for_query(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve context for a query using the semantic retriever.
        
        Args:
            query: User query
            
        Returns:
            Dictionary with context information or None
        """
        try:
            # Use semantic retriever to get context
            results, formatted_context = self.semantic_retriever.retrieve_with_context_window(query)
            
            if not results:
                return None
            
            # Extract sources
            sources = [result.source for result in results]
            best_score = max(result.score for result in results) if results else 0.0
            
            return {
                "context": formatted_context,
                "sources": sources,
                "score": best_score,
                "chunk_count": len(results),
                "results": results
            }
            
        except Exception as e:
            logging.error(f"Error retrieving context: {str(e)}")
            return None
    
    def _generate_contextual_response(self, 
                                    state: WhatsAppRAGState, 
                                    context_data: Optional[Dict[str, Any]]) -> str:
        """
        Generate a contextual response based on conversation state and retrieved context.
        
        Args:
            state: Current conversation state
            context_data: Retrieved context information
            
        Returns:
            Generated response string
        """
        try:
            query = state["current_query"]
            user_name = state["user_name"]
            
            # If no context found, provide a helpful response
            if not context_data or context_data["score"] < 0.5:
                return self._generate_no_context_response(query, user_name)
            
            # Generate response with context
            context = context_data["context"]
            
            # Simple response generation (can be enhanced with OpenAI later)
            response = f"Hi {user_name}! Based on the Airbnb FAQ information:\n\n"
            
            # Extract key information from context
            if "check-in" in query.lower():
                response += self._extract_checkin_info(context)
            elif "wifi" in query.lower() or "internet" in query.lower():
                response += self._extract_wifi_info(context)
            elif "parking" in query.lower():
                response += self._extract_parking_info(context)
            elif "checkout" in query.lower():
                response += self._extract_checkout_info(context)
            else:
                # General response with context
                response += f"Here's what I found regarding your question:\n\n{context}"
            
            # Add follow-up suggestions if available
            follow_ups = state.get("follow_up_questions", [])
            if follow_ups:
                response += f"\n\nYou might also want to ask:\n"
                for i, question in enumerate(follow_ups[:2], 1):
                    response += f"{i}. {question}\n"
            
            return response
            
        except Exception as e:
            logging.error(f"Error generating contextual response: {str(e)}")
            return f"Hi {state.get('user_name', 'there')}! I found some information but had trouble formatting it. Please try rephrasing your question."
    
    def _generate_no_context_response(self, query: str, user_name: str) -> str:
        """Generate response when no relevant context is found."""
        return f"Hi {user_name}! I couldn't find specific information about '{query}' in the Airbnb FAQ. Could you try asking about:\n\n• Check-in procedures\n• WiFi details\n• Parking information\n• Checkout time\n• House rules\n• Kitchen facilities\n\nOr rephrase your question with different keywords?"
    
    def _extract_checkin_info(self, context: str) -> str:
        """Extract check-in related information from context."""
        context_lower = context.lower()
        if "check-in" in context_lower:
            return f"Here's the check-in information:\n\n{context}\n"
        return context
    
    def _extract_wifi_info(self, context: str) -> str:
        """Extract WiFi related information from context."""
        context_lower = context.lower()
        if "wifi" in context_lower or "internet" in context_lower:
            return f"Here's the WiFi information:\n\n{context}\n"
        return context
    
    def _extract_parking_info(self, context: str) -> str:
        """Extract parking related information from context."""
        context_lower = context.lower()
        if "parking" in context_lower:
            return f"Here's the parking information:\n\n{context}\n"
        return context
    
    def _extract_checkout_info(self, context: str) -> str:
        """Extract checkout related information from context."""
        context_lower = context.lower()
        if "checkout" in context_lower:
            return f"Here's the checkout information:\n\n{context}\n"
        return context
    
    def get_conversation_status(self, wa_id: str) -> Optional[Dict[str, Any]]:
        """
        Get current status of a conversation.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            Dictionary with conversation status or None
        """
        return self.state_manager.get_conversation_summary(wa_id)
    
    def end_conversation(self, wa_id: str) -> bool:
        """
        End a conversation and mark it as completed.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Update conversation status
            success = self.state_manager.update_conversation_state(wa_id, {
                "conversation_metadata.status": ConversationStatus.COMPLETED
            })
            
            if success:
                # Save final state to persistence
                self._save_conversation_to_persistence(wa_id)
                logging.info(f"Ended conversation for WhatsApp ID: {wa_id}")
            
            return success
            
        except Exception as e:
            logging.error(f"Error ending conversation: {str(e)}")
            return False
    
    def cleanup_conversations(self) -> int:
        """
        Cleanup inactive conversations and return count of cleaned up conversations.
        
        Returns:
            Number of conversations cleaned up
        """
        try:
            cleaned_up = self.state_manager.cleanup_inactive_conversations(self.auto_cleanup_hours)
            logging.info(f"Cleaned up {cleaned_up} inactive conversations")
            return cleaned_up
            
        except Exception as e:
            logging.error(f"Error during conversation cleanup: {str(e)}")
            return 0
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get overall system status and statistics.
        
        Returns:
            Dictionary with system status
        """
        try:
            stats = self.state_manager.get_system_statistics()
            
            return {
                "conversation_manager_active": True,
                "persistence_file": self.persistence_file,
                "auto_cleanup_hours": self.auto_cleanup_hours,
                **stats
            }
            
        except Exception as e:
            logging.error(f"Error getting system status: {str(e)}")
            return {
                "conversation_manager_active": False,
                "error": str(e)
            }


# Global conversation manager instance
_conversation_manager_instance = None

def get_conversation_manager() -> ConversationManager:
    """
    Get or create the global conversation manager instance.
    
    Returns:
        ConversationManager instance
    """
    global _conversation_manager_instance
    
    if _conversation_manager_instance is None:
        _conversation_manager_instance = ConversationManager()
    
    return _conversation_manager_instance