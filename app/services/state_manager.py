import logging
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


class ConversationStatus(Enum):
    """Enum for conversation status tracking."""
    ACTIVE = "active"
    WAITING = "waiting"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class RetrievedContext:
    """Data class for retrieved document context."""
    query: str
    context: str
    sources: List[str]
    score: float
    retrieval_time: datetime
    chunk_count: int


@dataclass
class ConversationMetadata:
    """Metadata for conversation tracking."""
    wa_id: str
    user_name: str
    start_time: datetime
    last_activity: datetime
    message_count: int
    status: ConversationStatus
    conversation_summary: Optional[str] = None


class WhatsAppRAGState(TypedDict):
    """
    LangGraph state schema for WhatsApp RAG conversations.
    
    This state maintains all necessary information for multi-turn
    conversations with context retrieval and memory.
    """
    # Core conversation tracking
    messages: Annotated[List[BaseMessage], add_messages]
    wa_id: str
    user_name: str
    
    # Current interaction context
    current_query: str
    retrieved_context: Optional[RetrievedContext]
    response_generated: bool
    
    # Conversation memory and state
    conversation_metadata: ConversationMetadata
    conversation_history: List[Dict[str, Any]]
    
    # RAG-specific state
    context_relevance_score: float
    last_retrieval_time: Optional[datetime]
    retrieval_cache: Dict[str, RetrievedContext]
    
    # Response management
    pending_response: Optional[str]
    response_status: str
    error_message: Optional[str]
    
    # Multi-turn conversation support
    conversation_context: str
    follow_up_questions: List[str]
    clarification_needed: bool


class StateManager:
    """
    LangGraph State Manager for WhatsApp RAG conversations.
    
    Manages conversation state, context retrieval state, and response state
    for multi-turn conversations with memory and context persistence.
    """
    
    def __init__(self):
        """Initialize the state manager with memory checkpointing."""
        self.memory = MemorySaver()
        self.active_conversations: Dict[str, WhatsAppRAGState] = {}
        
        # State tracking statistics
        self.conversation_stats = {
            "total_conversations": 0,
            "active_conversations": 0,
            "total_messages": 0,
            "total_retrievals": 0
        }
        
        logging.info("StateManager initialized with LangGraph memory checkpointing")
    
    def create_conversation_state(self, 
                                wa_id: str, 
                                user_name: str,
                                initial_message: str) -> WhatsAppRAGState:
        """
        Create a new conversation state for a WhatsApp user.
        
        Args:
            wa_id: WhatsApp user ID
            user_name: User's display name
            initial_message: First message from user
            
        Returns:
            Initialized WhatsAppRAGState
        """
        current_time = datetime.now()
        
        # Create conversation metadata
        metadata = ConversationMetadata(
            wa_id=wa_id,
            user_name=user_name,
            start_time=current_time,
            last_activity=current_time,
            message_count=1,
            status=ConversationStatus.ACTIVE
        )
        
        # Initialize state
        state = WhatsAppRAGState(
            messages=[HumanMessage(content=initial_message)],
            wa_id=wa_id,
            user_name=user_name,
            current_query=initial_message,
            retrieved_context=None,
            response_generated=False,
            conversation_metadata=metadata,
            conversation_history=[],
            context_relevance_score=0.0,
            last_retrieval_time=None,
            retrieval_cache={},
            pending_response=None,
            response_status="initialized",
            error_message=None,
            conversation_context="",
            follow_up_questions=[],
            clarification_needed=False
        )
        
        # Track in active conversations
        self.active_conversations[wa_id] = state
        self.conversation_stats["total_conversations"] += 1
        self.conversation_stats["active_conversations"] += 1
        
        logging.info(f"Created new conversation state for WhatsApp ID: {wa_id}")
        return state
    
    def get_conversation_state(self, wa_id: str) -> Optional[WhatsAppRAGState]:
        """
        Retrieve conversation state for a WhatsApp user.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            WhatsAppRAGState if exists, None otherwise
        """
        return self.active_conversations.get(wa_id)
    
    def update_conversation_state(self, 
                                wa_id: str, 
                                updates: Dict[str, Any]) -> bool:
        """
        Update conversation state with new information.
        
        Args:
            wa_id: WhatsApp user ID
            updates: Dictionary of state updates
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if wa_id not in self.active_conversations:
                logging.warning(f"Conversation state not found for WhatsApp ID: {wa_id}")
                return False
            
            state = self.active_conversations[wa_id]
            
            # Update state fields
            for key, value in updates.items():
                if key in state:
                    state[key] = value
            
            # Update metadata
            state["conversation_metadata"].last_activity = datetime.now()
            
            # Update statistics
            if "messages" in updates:
                self.conversation_stats["total_messages"] += 1
                state["conversation_metadata"].message_count += 1
            
            logging.info(f"Updated conversation state for WhatsApp ID: {wa_id}")
            return True
            
        except Exception as e:
            logging.error(f"Error updating conversation state: {str(e)}")
            return False
    
    def add_message_to_conversation(self, 
                                  wa_id: str, 
                                  message: BaseMessage) -> bool:
        """
        Add a message to the conversation history.
        
        Args:
            wa_id: WhatsApp user ID
            message: Message to add
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if wa_id not in self.active_conversations:
                logging.warning(f"Conversation not found for WhatsApp ID: {wa_id}")
                return False
            
            state = self.active_conversations[wa_id]
            state["messages"].append(message)
            
            # Update conversation history
            message_dict = {
                "type": "human" if isinstance(message, HumanMessage) else "ai",
                "content": message.content,
                "timestamp": datetime.now().isoformat()
            }
            state["conversation_history"].append(message_dict)
            
            # Update metadata
            state["conversation_metadata"].last_activity = datetime.now()
            state["conversation_metadata"].message_count += 1
            self.conversation_stats["total_messages"] += 1
            
            logging.info(f"Added message to conversation for WhatsApp ID: {wa_id}")
            return True
            
        except Exception as e:
            logging.error(f"Error adding message to conversation: {str(e)}")
            return False
    
    def update_context_state(self, 
                           wa_id: str, 
                           retrieved_context: RetrievedContext) -> bool:
        """
        Update the retrieved context state for a conversation.
        
        Args:
            wa_id: WhatsApp user ID
            retrieved_context: Retrieved context information
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if wa_id not in self.active_conversations:
                return False
            
            state = self.active_conversations[wa_id]
            
            # Update context state
            state["retrieved_context"] = retrieved_context
            state["context_relevance_score"] = retrieved_context.score
            state["last_retrieval_time"] = retrieved_context.retrieval_time
            
            # Cache the retrieval for potential reuse
            cache_key = retrieved_context.query.lower().strip()
            state["retrieval_cache"][cache_key] = retrieved_context
            
            # Update conversation context for multi-turn support
            state["conversation_context"] = retrieved_context.context
            
            # Update statistics
            self.conversation_stats["total_retrievals"] += 1
            
            logging.info(f"Updated context state for WhatsApp ID: {wa_id} (score: {retrieved_context.score:.2f})")
            return True
            
        except Exception as e:
            logging.error(f"Error updating context state: {str(e)}")
            return False
    
    def update_response_state(self, 
                            wa_id: str, 
                            response: str, 
                            status: str = "completed") -> bool:
        """
        Update the response state for a conversation.
        
        Args:
            wa_id: WhatsApp user ID
            response: Generated response
            status: Response status
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if wa_id not in self.active_conversations:
                return False
            
            state = self.active_conversations[wa_id]
            
            # Update response state
            state["pending_response"] = response
            state["response_status"] = status
            state["response_generated"] = True
            
            # Add AI message to conversation
            ai_message = AIMessage(content=response)
            self.add_message_to_conversation(wa_id, ai_message)
            
            # Generate follow-up questions if context is relevant
            if state.get("context_relevance_score", 0) > 0.7:
                state["follow_up_questions"] = self._generate_follow_up_questions(
                    state["retrieved_context"]
                )
            
            logging.info(f"Updated response state for WhatsApp ID: {wa_id} (status: {status})")
            return True
            
        except Exception as e:
            logging.error(f"Error updating response state: {str(e)}")
            return False
    
    def get_conversation_summary(self, wa_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a summary of the conversation state.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            Dictionary with conversation summary
        """
        try:
            if wa_id not in self.active_conversations:
                return None
            
            state = self.active_conversations[wa_id]
            metadata = state["conversation_metadata"]
            
            summary = {
                "wa_id": wa_id,
                "user_name": metadata.user_name,
                "status": metadata.status.value,
                "start_time": metadata.start_time.isoformat(),
                "last_activity": metadata.last_activity.isoformat(),
                "message_count": metadata.message_count,
                "current_query": state["current_query"],
                "has_context": state["retrieved_context"] is not None,
                "context_score": state["context_relevance_score"],
                "response_ready": state["response_generated"],
                "follow_up_available": len(state["follow_up_questions"]) > 0,
                "conversation_length": len(state["messages"])
            }
            
            return summary
            
        except Exception as e:
            logging.error(f"Error getting conversation summary: {str(e)}")
            return None
    
    def cleanup_inactive_conversations(self, max_age_hours: int = 24) -> int:
        """
        Clean up inactive conversations older than specified hours.
        
        Args:
            max_age_hours: Maximum age in hours before cleanup
            
        Returns:
            Number of conversations cleaned up
        """
        try:
            current_time = datetime.now()
            cutoff_time = current_time.timestamp() - (max_age_hours * 3600)
            
            inactive_conversations = []
            
            for wa_id, state in self.active_conversations.items():
                last_activity = state["conversation_metadata"].last_activity
                if last_activity.timestamp() < cutoff_time:
                    inactive_conversations.append(wa_id)
            
            # Remove inactive conversations
            for wa_id in inactive_conversations:
                del self.active_conversations[wa_id]
                self.conversation_stats["active_conversations"] -= 1
            
            logging.info(f"Cleaned up {len(inactive_conversations)} inactive conversations")
            return len(inactive_conversations)
            
        except Exception as e:
            logging.error(f"Error during conversation cleanup: {str(e)}")
            return 0
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """
        Get system-wide conversation statistics.
        
        Returns:
            Dictionary with system statistics
        """
        return {
            **self.conversation_stats,
            "active_conversation_ids": list(self.active_conversations.keys()),
            "memory_saver_active": self.memory is not None,
            "timestamp": datetime.now().isoformat()
        }
    
    def _generate_follow_up_questions(self, 
                                    context: Optional[RetrievedContext]) -> List[str]:
        """
        Generate follow-up questions based on retrieved context.
        
        Args:
            context: Retrieved context information
            
        Returns:
            List of follow-up questions
        """
        if not context or not context.context:
            return []
        
        # Simple follow-up generation based on context content
        follow_ups = []
        
        # Check for common patterns in Airbnb FAQ context
        context_lower = context.context.lower()
        
        if "check-in" in context_lower:
            follow_ups.append("What time is check-in?")
            follow_ups.append("Do I need to contact you before arriving?")
        
        if "wifi" in context_lower or "internet" in context_lower:
            follow_ups.append("What's the WiFi password?")
        
        if "parking" in context_lower:
            follow_ups.append("Is parking free?")
        
        if "checkout" in context_lower:
            follow_ups.append("What time is checkout?")
        
        if "kitchen" in context_lower or "cooking" in context_lower:
            follow_ups.append("What kitchen facilities are available?")
        
        return follow_ups[:3]  # Limit to 3 follow-ups


# Global state manager instance
_state_manager_instance = None

def get_state_manager() -> StateManager:
    """
    Get or create the global state manager instance.
    
    Returns:
        StateManager instance
    """
    global _state_manager_instance
    
    if _state_manager_instance is None:
        _state_manager_instance = StateManager()
    
    return _state_manager_instance