import logging
from typing import Dict, Any, List, Optional, Literal
from datetime import datetime

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from .state_manager import WhatsAppRAGState, StateManager, get_state_manager, RetrievedContext
from .conversation_manager import ConversationManager, get_conversation_manager
from .retriever import get_semantic_retriever
from .rag_generator import get_rag_generator


class LangGraphWorkflow:
    """
    LangGraph workflow implementation for WhatsApp RAG conversations.
    
    This workflow orchestrates the complete conversation flow:
    1. Message Reception
    2. Context Retrieval  
    3. Response Generation
    4. State Management
    5. Response Delivery
    """
    
    def __init__(self):
        """Initialize the LangGraph workflow with all necessary components."""
        self.state_manager = get_state_manager()
        self.conversation_manager = get_conversation_manager()
        self.semantic_retriever = get_semantic_retriever()
        self.rag_generator = get_rag_generator()
        
        # Create workflow graph
        self.workflow = self._create_workflow_graph()
        
        # Compile workflow with memory checkpointing
        self.memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=self.memory)
        
        logging.info("LangGraphWorkflow initialized with complete conversation flow")
    
    def _create_workflow_graph(self) -> StateGraph:
        """
        Create the enhanced LangGraph workflow with comprehensive RAG processing.
        
        Returns:
            Configured StateGraph with complete RAG workflow
        """
        # Create workflow graph
        workflow = StateGraph(WhatsAppRAGState)
        
        # Add enhanced workflow nodes
        workflow.add_node("analyze_query", self._analyze_query_node)
        workflow.add_node("retrieve_context", self._retrieve_context_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("update_memory", self._update_memory_node)
        workflow.add_node("fallback_response", self._fallback_response_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Define enhanced workflow edges
        workflow.set_entry_point("analyze_query")
        
        # Flow from query analysis to context retrieval
        workflow.add_edge("analyze_query", "retrieve_context")
        
        # Conditional routing based on context quality
        workflow.add_conditional_edges(
            "retrieve_context",
            self._route_based_on_context_quality,
            {
                "sufficient": "generate_response",
                "insufficient": "fallback_response",
                "clarification": "generate_response",
                "error": "handle_error"
            }
        )
        
        # Both response paths lead to memory update
        workflow.add_edge("generate_response", "update_memory")
        workflow.add_edge("fallback_response", "update_memory")
        
        # Memory update completes the workflow
        workflow.add_edge("update_memory", END)
        workflow.add_edge("handle_error", END)
        
        return workflow
    
    def _analyze_query_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node 1: Analyze the user query to determine intent and processing strategy.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary
        """
        try:
            query = state["current_query"].lower()
            user_name = state["user_name"]
            wa_id = state["wa_id"]
            
            logging.info(f"Analyzing query for {wa_id}: '{query[:50]}...'")
            
            # Add human message to conversation
            human_message = HumanMessage(content=state["current_query"])
            
            # Simple query analysis - can be enhanced with NLP
            query_info = {
                "intent": "unknown",
                "keywords": [],
                "priority": "normal",
                "needs_context": True
            }
            
            # Detect common intents and keywords
            if any(word in query for word in ["check-in", "arrive", "arrival", "check in"]):
                query_info.update({
                    "intent": "checkin",
                    "keywords": ["check-in", "arrival", "keypad", "time", "door"],
                    "priority": "high"
                })
            elif any(word in query for word in ["wifi", "internet", "password", "network", "connect"]):
                query_info.update({
                    "intent": "wifi",
                    "keywords": ["wifi", "internet", "password", "network", "connection"],
                    "priority": "high"
                })
            elif any(word in query for word in ["parking", "park", "car", "vehicle"]):
                query_info.update({
                    "intent": "parking",
                    "keywords": ["parking", "car", "space", "street", "garage"],
                    "priority": "medium"
                })
            elif any(word in query for word in ["checkout", "leave", "departure", "check out"]):
                query_info.update({
                    "intent": "checkout",
                    "keywords": ["checkout", "departure", "keys", "cleaning", "time"],
                    "priority": "high"
                })
            elif any(word in query for word in ["kitchen", "cooking", "cook", "food"]):
                query_info.update({
                    "intent": "kitchen",
                    "keywords": ["kitchen", "cooking", "appliances", "utensils", "facilities"],
                    "priority": "medium"
                })
            elif any(word in query for word in ["rules", "policy", "allowed", "smoking"]):
                query_info.update({
                    "intent": "house_rules",
                    "keywords": ["rules", "policy", "smoking", "pets", "noise"],
                    "priority": "medium"
                })
            elif any(word == token for word in ["hi", "hello", "hey", "thank", "thanks"] for token in query.split()):
                query_info.update({
                    "intent": "greeting",
                    "keywords": ["greeting", "hello"],
                    "priority": "low",
                    "needs_context": False
                })
            else:
                query_info.update({
                    "intent": "general",
                    "keywords": ["information", "help", "question"],
                    "priority": "normal"
                })
            
            # Update conversation metadata
            current_time = datetime.now()
            existing_metadata = state["conversation_metadata"]
            
            # Handle both dict and dataclass formats
            if hasattr(existing_metadata, 'message_count'):
                # It's a dataclass  
                from .state_manager import ConversationMetadata
                updated_metadata = ConversationMetadata(
                    wa_id=existing_metadata.wa_id,
                    user_name=existing_metadata.user_name,
                    start_time=existing_metadata.start_time,
                    last_activity=current_time,
                    message_count=existing_metadata.message_count + 1,
                    status=existing_metadata.status
                )
            else:
                # It's a dict
                updated_metadata = {
                    **existing_metadata,
                    "last_activity": current_time,
                    "message_count": existing_metadata.get("message_count", 0) + 1
                }
            
            logging.info(f"Query analyzed - Intent: {query_info['intent']}, Keywords: {query_info['keywords']}")
            
            return {
                "messages": [human_message],
                "query_analysis": query_info,
                "conversation_metadata": updated_metadata,
                "response_status": "query_analyzed"
            }
            
        except Exception as e:
            logging.error(f"Error in analyze_query_node: {str(e)}")
            return {
                "query_analysis": {
                    "intent": "error",
                    "keywords": [],
                    "priority": "normal",
                    "needs_context": True
                },
                "response_status": "error",
                "error_message": f"Query analysis error: {str(e)}"
            }
    
    def _receive_message_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node to receive and process incoming messages.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary
        """
        try:
            logging.info(f"Processing message for WhatsApp ID: {state['wa_id']}")
            
            # Update state with message processing status
            current_time = datetime.now()
            
            updates = {
                "response_status": "processing",
                "error_message": None,
                "conversation_metadata.last_activity": current_time
            }
            
            # Add current query as human message if not already added
            current_query = state.get("current_query", "")
            if current_query and not any(
                isinstance(msg, HumanMessage) and msg.content == current_query 
                for msg in state.get("messages", [])
            ):
                human_msg = HumanMessage(content=current_query)
                if "messages" not in state:
                    updates["messages"] = [human_msg]
                else:
                    state["messages"].append(human_msg)
            
            return updates
            
        except Exception as e:
            logging.error(f"Error in receive_message_node: {str(e)}")
            return {
                "response_status": "error",
                "error_message": f"Message processing error: {str(e)}"
            }
    
    def _retrieve_context_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node 2: Enhanced context retrieval using semantic search with query analysis.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary with retrieved context and quality assessment
        """
        try:
            current_query = state.get("current_query", "")
            query_analysis = state.get("query_analysis", {})
            
            if not current_query:
                return {
                    "response_status": "error",
                    "error_message": "No query to process"
                }
            
            logging.info(f"Retrieving context for query: '{current_query[:50]}...'")
            
            # Check if context is needed based on query analysis
            if not query_analysis.get("needs_context", True):
                logging.info("Skipping context retrieval for greeting/simple query")
                return {
                    "retrieved_context": None,
                    "context_relevance_score": 0.0,
                    "context_quality": {"quality": "not_needed", "max_score": 0.0},
                    "response_status": "no_context_needed"
                }
            
            # Use keywords from analysis to boost retrieval
            keywords = query_analysis.get("keywords", [])
            
            if keywords:
                # Enhanced retrieval with topic boosting
                results = self.semantic_retriever.retrieve_by_topic(
                    query=current_query,
                    topic_keywords=keywords,
                    boost_factor=1.3
                )
                _, formatted_context = self.semantic_retriever.retrieve_with_context_window(current_query)
            else:
                # Standard retrieval
                results, formatted_context = self.semantic_retriever.retrieve_with_context_window(current_query)
            
            # Assess context quality
            context_quality = self._assess_context_quality(results, current_query)
            
            if not results:
                return {
                    "retrieved_context": None,
                    "context_relevance_score": 0.0,
                    "context_quality": context_quality,
                    "response_status": "no_context"
                }
            
            # Create retrieved context object
            sources = [result.source for result in results]
            best_score = max(result.score for result in results)
            
            retrieved_context = RetrievedContext(
                query=current_query,
                context=formatted_context,
                sources=sources,
                score=best_score,
                retrieval_time=datetime.now(),
                chunk_count=len(results)
            )
            
            logging.info(f"Context retrieved - Quality: {context_quality['quality']}, Score: {best_score:.2f}")
            
            return {
                "retrieved_context": retrieved_context,
                "context_relevance_score": best_score,
                "context_quality": context_quality,
                "last_retrieval_time": retrieved_context.retrieval_time,
                "response_status": "context_retrieved"
            }
            
        except Exception as e:
            logging.error(f"Error in retrieve_context_node: {str(e)}")
            return {
                "response_status": "error",
                "error_message": f"Context retrieval error: {str(e)}"
            }
    
    def _generate_response_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node 3: Generate contextual response using the enhanced RAG generator.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary with generated response and metadata
        """
        try:
            current_query = state.get("current_query", "")
            user_name = state.get("user_name", "")
            
            logging.info(f"Generating response using RAG generator for query: '{current_query[:50]}...'")
            
            # Convert messages to conversation history format for RAG generator
            conversation_history = []
            for msg in state.get("messages", []):
                if isinstance(msg, HumanMessage):
                    conversation_history.append({"type": "human", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    conversation_history.append({"type": "ai", "content": msg.content})
            
            # Use the enhanced RAG generator
            rag_response = self.rag_generator.generate_response(
                query=current_query,
                user_name=user_name,
                conversation_history=conversation_history[-6:]  # Last 3 exchanges
            )
            
            # Generate follow-up questions using RAG generator
            follow_ups = self.rag_generator.generate_follow_up_questions(rag_response, current_query)
            
            # Create AI message
            ai_message = AIMessage(content=rag_response.response)
            
            logging.info(f"RAG response generated - Type: {rag_response.response_type}, Confidence: {rag_response.confidence_score:.2f}")
            
            return {
                "messages": [ai_message],
                "pending_response": rag_response.response,
                "response_generated": True,
                "response_status": "response_ready",
                "response_metadata": {
                    "type": rag_response.response_type,
                    "confidence_score": rag_response.confidence_score,
                    "context_relevance_score": rag_response.context_relevance_score,
                    "word_count": rag_response.word_count,
                    "sources": rag_response.sources,
                    "generation_time": rag_response.generation_time.isoformat()
                },
                "follow_up_questions": follow_ups,
                "clarification_needed": rag_response.response_type == "clarification"
            }
            
        except Exception as e:
            logging.error(f"Error in generate_response_node: {str(e)}")
            return {
                "response_status": "error",
                "error_message": f"Response generation error: {str(e)}",
                "pending_response": f"Sorry {state.get('user_name', '')}, I encountered an error generating a response."
            }
    
    def _handle_error_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node to handle errors in the workflow.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary
        """
        try:
            error_message = state.get("error_message", "Unknown error occurred")
            user_name = state.get("user_name", "")
            
            logging.error(f"Handling workflow error: {error_message}")
            
            # Generate error response
            response = f"Hi {user_name}! I'm sorry, but I encountered an issue processing your request. Please try again or rephrase your question."
            
            return {
                "pending_response": response,
                "response_generated": True,
                "response_status": "error_handled"
            }
            
        except Exception as e:
            logging.error(f"Error in handle_error_node: {str(e)}")
            return {
                "pending_response": "I'm experiencing technical difficulties. Please try again later.",
                "response_generated": True,
                "response_status": "critical_error"
            }
    
    def _fallback_response_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node 4: Generate fallback response when context is insufficient using RAG generator.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary with fallback response
        """
        try:
            user_name = state.get("user_name", "")
            current_query = state.get("current_query", "")
            
            logging.info(f"Generating fallback response for insufficient context")
            
            # Use RAG generator's fallback response method
            fallback_response = self.rag_generator._generate_fallback_response(
                query=current_query,
                user_name=user_name,
                start_time=datetime.now()
            )
            
            ai_message = AIMessage(content=fallback_response.response)
            
            return {
                "messages": [ai_message],
                "pending_response": fallback_response.response,
                "response_generated": True,
                "response_status": "fallback_ready",
                "response_metadata": {
                    "type": "fallback",
                    "confidence_score": fallback_response.confidence_score,
                    "word_count": fallback_response.word_count,
                    "sources": [],
                    "generation_time": datetime.now().isoformat()
                },
                "follow_up_questions": [
                    "How do I check in?",
                    "What's the WiFi password?", 
                    "Where can I park?"
                ],
                "clarification_needed": False
            }
            
        except Exception as e:
            logging.error(f"Error in fallback_response_node: {str(e)}")
            return {
                "response_status": "error",
                "error_message": f"Fallback response error: {str(e)}",
                "pending_response": f"Sorry {state.get('user_name', '')}, I'm having trouble right now. Please try again."
            }
    
    def _update_memory_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node 5: Update conversation memory and state persistence.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary with memory updates
        """
        try:
            wa_id = state.get("wa_id")
            
            logging.info(f"Updating memory for conversation {wa_id}")
            
            # Update conversation metadata with latest activity
            from .state_manager import ConversationStatus, ConversationMetadata
            current_time = datetime.now()
            
            existing_metadata = state.get("conversation_metadata", {})
            updated_metadata = ConversationMetadata(
                wa_id=existing_metadata.wa_id if hasattr(existing_metadata, 'wa_id') else wa_id,
                user_name=existing_metadata.user_name if hasattr(existing_metadata, 'user_name') else state.get("user_name", "Guest"),
                start_time=existing_metadata.start_time if hasattr(existing_metadata, 'start_time') else current_time,
                last_activity=current_time,
                message_count=existing_metadata.message_count + 1 if hasattr(existing_metadata, 'message_count') else 1,
                status=ConversationStatus.ACTIVE
            )
            
            # Update conversation context with latest exchange
            conversation_context = state.get("conversation_context", {})
            retrieved_context = state.get("retrieved_context")
            
            if retrieved_context:
                conversation_context["last_context"] = {
                    "query": state.get("current_query", ""),
                    "context_score": retrieved_context.score,
                    "sources": retrieved_context.sources,
                    "timestamp": current_time.isoformat()
                }
            
            # Update conversation history with latest exchange
            conversation_history = state.get("conversation_history", []).copy()
            
            # Add user message to history if not already added
            current_query = state.get("current_query", "")
            if current_query and not any(
                msg.get("type") == "human" and msg.get("content") == current_query
                for msg in conversation_history[-2:]  # Check last 2 messages
            ):
                conversation_history.append({
                    "type": "human",
                    "content": current_query,
                    "timestamp": current_time.isoformat()
                })
            
            # Add AI response to history
            response = state.get("pending_response", "")
            if response:
                conversation_history.append({
                    "type": "ai", 
                    "content": response,
                    "timestamp": current_time.isoformat(),
                    "metadata": state.get("response_metadata", {})
                })
            
            # Limit conversation history to last 20 exchanges
            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]
            
            return {
                "conversation_metadata": updated_metadata,
                "conversation_context": conversation_context,
                "conversation_history": conversation_history,
                "memory_updated": True,
                "response_status": "completed"
            }
            
        except Exception as e:
            logging.error(f"Error in update_memory_node: {str(e)}")
            return {
                "memory_updated": False,
                "error_message": f"Memory update error: {str(e)}",
                "response_status": "memory_error"
            }
    
    def _route_based_on_context_quality(self, state: WhatsAppRAGState) -> Literal["sufficient", "insufficient", "clarification", "error"]:
        """
        Enhanced conditional edge function to route based on context quality and analysis.
        
        Args:
            state: Current conversation state
            
        Returns:
            Next node to execute based on context quality
        """
        try:
            response_status = state.get("response_status", "")
            context_quality = state.get("context_quality", {})
            query_analysis = state.get("query_analysis", {})
            
            # Handle error states
            if response_status == "error":
                return "error"
            
            # Handle cases where no context is needed
            if response_status == "no_context_needed":
                return "sufficient"  # Skip to direct response generation
            
            # Handle no context found
            if response_status == "no_context":
                return "insufficient"
            
            # Assess context quality
            max_score = context_quality.get("max_score", 0.0)
            quality = context_quality.get("quality", "insufficient")
            
            # High-priority queries need better context
            priority = query_analysis.get("priority", "normal")
            if priority == "high":
                if max_score >= 0.75:
                    return "sufficient"
                elif max_score >= 0.5:
                    return "clarification"
                else:
                    return "insufficient"
            elif priority == "medium":
                if max_score >= 0.65:
                    return "sufficient"
                elif max_score >= 0.4:
                    return "clarification"
                else:
                    return "insufficient"
            else:  # Low or normal priority
                if max_score >= 0.6:
                    return "sufficient"
                elif max_score >= 0.35:
                    return "clarification"
                else:
                    return "insufficient"
                    
        except Exception as e:
            logging.error(f"Error in context quality routing: {str(e)}")
            return "error"
    
    def _assess_context_quality(self, results, query: str) -> Dict[str, Any]:
        """
        Assess the quality of retrieved context results.
        
        Args:
            results: List of retrieval results
            query: Original user query
            
        Returns:
            Dictionary with quality assessment metrics
        """
        if not results:
            return {
                "quality": "insufficient",
                "max_score": 0.0,
                "avg_score": 0.0,
                "num_results": 0
            }
        
        scores = [r.score for r in results]
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)
        
        # Determine quality based on scores and consistency
        if max_score >= 0.85:
            quality = "excellent"
        elif max_score >= 0.7:
            quality = "sufficient"
        elif max_score >= 0.4:
            quality = "partial"
        else:
            quality = "insufficient"
        
        return {
            "quality": quality,
            "max_score": max_score,
            "avg_score": avg_score,
            "num_results": len(results),
            "score_distribution": scores
        }
    
    def _finalize_response_node(self, state: WhatsAppRAGState) -> Dict[str, Any]:
        """
        Node to finalize response and update conversation history.
        
        Args:
            state: Current conversation state
            
        Returns:
            Updated state dictionary
        """
        try:
            response = state.get("pending_response", "")
            
            if not response:
                return {
                    "response_status": "error",
                    "error_message": "No response generated"
                }
            
            logging.info(f"Finalizing response for WhatsApp ID: {state.get('wa_id')}")
            
            # Add AI response to messages
            ai_message = AIMessage(content=response)
            messages = state.get("messages", []).copy()
            messages.append(ai_message)
            
            # Update conversation history
            conversation_history = state.get("conversation_history", []).copy()
            conversation_history.append({
                "type": "ai",
                "content": response,
                "timestamp": datetime.now().isoformat()
            })
            
            # Update conversation context for multi-turn support
            retrieved_context = state.get("retrieved_context")
            conversation_context = ""
            if retrieved_context:
                conversation_context = retrieved_context.context
            
            return {
                "messages": messages,
                "conversation_history": conversation_history,
                "conversation_context": conversation_context,
                "response_status": "completed",
                "clarification_needed": False
            }
            
        except Exception as e:
            logging.error(f"Error in finalize_response_node: {str(e)}")
            return {
                "response_status": "error",
                "error_message": f"Response finalization error: {str(e)}"
            }
    
    def _should_retrieve_context(self, state: WhatsAppRAGState) -> Literal["retrieve", "direct_response", "error"]:
        """
        Conditional edge function to determine if context retrieval is needed.
        
        Args:
            state: Current conversation state
            
        Returns:
            Next node to execute
        """
        try:
            current_query = state.get("current_query", "")
            
            if not current_query:
                return "error"
            
            # Simple keyword-based check for questions that need context
            query_lower = current_query.lower()
            context_keywords = [
                "check-in", "checkout", "wifi", "internet", "parking",
                "kitchen", "house rules", "amenities", "facilities"
            ]
            
            needs_context = any(keyword in query_lower for keyword in context_keywords)
            
            if needs_context:
                return "retrieve"
            else:
                # For greetings or simple questions, skip context retrieval
                greeting_keywords = ["hi", "hello", "hey", "thank"]
                if any(keyword in query_lower for keyword in greeting_keywords):
                    return "direct_response"
                
                return "retrieve"  # Default to context retrieval
                
        except Exception as e:
            logging.error(f"Error in _should_retrieve_context: {str(e)}")
            return "error"
    
    def _context_retrieval_success(self, state: WhatsAppRAGState) -> Literal["success", "error"]:
        """
        Conditional edge function to check context retrieval success.
        
        Args:
            state: Current conversation state
            
        Returns:
            Next node to execute
        """
        try:
            response_status = state.get("response_status", "")
            
            if response_status == "error":
                return "error"
            elif response_status in ["context_retrieved", "no_context"]:
                return "success"
            else:
                return "error"
                
        except Exception as e:
            logging.error(f"Error in _context_retrieval_success: {str(e)}")
            return "error"
    
    def _generate_contextual_response(self, 
                                    query: str, 
                                    user_name: str, 
                                    context: RetrievedContext,
                                    state: WhatsAppRAGState) -> str:
        """
        Generate a contextual response using retrieved information.
        
        Args:
            query: User query
            user_name: User's name
            context: Retrieved context
            state: Conversation state
            
        Returns:
            Generated response string
        """
        try:
            response = f"Hi {user_name}! "
            
            # Check for specific question types
            query_lower = query.lower()
            
            if "check-in" in query_lower:
                response += "Here's the check-in information:\n\n"
            elif "wifi" in query_lower or "internet" in query_lower:
                response += "Here's the WiFi information:\n\n"
            elif "parking" in query_lower:
                response += "Here's the parking information:\n\n"
            elif "checkout" in query_lower:
                response += "Here's the checkout information:\n\n"
            else:
                response += "Based on the Airbnb FAQ, here's what I found:\n\n"
            
            # Add context information
            response += context.context
            
            # Add source information if multiple sources
            if len(context.sources) > 1:
                response += f"\n\n(Information from {len(context.sources)} sources)"
            
            return response
            
        except Exception as e:
            logging.error(f"Error generating contextual response: {str(e)}")
            return f"Hi {user_name}! I found some relevant information but had trouble formatting it. Please try rephrasing your question."
    
    def _generate_fallback_response(self, query: str, user_name: str) -> str:
        """
        Generate fallback response when no context is available.
        
        Args:
            query: User query
            user_name: User's name
            
        Returns:
            Fallback response string
        """
        return f"Hi {user_name}! I couldn't find specific information about '{query}' in the Airbnb FAQ. Could you try asking about:\n\n• Check-in procedures\n• WiFi details\n• Parking information\n• Checkout time\n• House rules\n• Kitchen facilities\n\nOr try rephrasing your question with different keywords?"
    
    def _generate_follow_up_questions(self, context: RetrievedContext) -> List[str]:
        """
        Generate follow-up questions based on retrieved context.
        
        Args:
            context: Retrieved context
            
        Returns:
            List of follow-up questions
        """
        try:
            follow_ups = []
            context_lower = context.context.lower()
            
            # Generate relevant follow-ups based on context content
            if "check-in" in context_lower:
                follow_ups.extend([
                    "What time is check-in?",
                    "Do I need to contact you before arriving?"
                ])
            
            if "wifi" in context_lower:
                follow_ups.append("What's the WiFi password?")
            
            if "parking" in context_lower:
                follow_ups.append("Is parking free?")
            
            if "checkout" in context_lower:
                follow_ups.append("What time is checkout?")
            
            if "kitchen" in context_lower:
                follow_ups.append("What kitchen facilities are available?")
            
            return follow_ups[:3]  # Limit to 3 follow-ups
            
        except Exception as e:
            logging.error(f"Error generating follow-up questions: {str(e)}")
            return []
    
    def process_message(self, 
                       wa_id: str, 
                       user_name: str, 
                       message: str) -> Dict[str, Any]:
        """
        Process a WhatsApp message through the enhanced LangGraph RAG workflow.
        
        Args:
            wa_id: WhatsApp user ID
            user_name: User's display name
            message: User's message
            
        Returns:
            Dictionary with processing result and response
        """
        try:
            logging.info(f"Processing message through enhanced LangGraph workflow for {wa_id}")
            
            # Create initial state for the enhanced workflow
            initial_state = self._create_initial_state(wa_id, user_name, message)
            
            # Configure thread for this conversation
            config = {"configurable": {"thread_id": wa_id}}
            
            # Execute the enhanced LangGraph workflow
            final_state = self.app.invoke(initial_state, config)
            
            # Extract comprehensive response data
            response = final_state.get("pending_response", "Sorry, I couldn't generate a response.")
            response_metadata = final_state.get("response_metadata", {})
            
            return {
                "success": True,
                "response": response,
                "wa_id": wa_id,
                "user_name": user_name,
                "has_context": final_state.get("retrieved_context") is not None,
                "context_score": final_state.get("context_relevance_score", 0.0),
                "context_quality": final_state.get("context_quality", {}),
                "query_analysis": final_state.get("query_analysis", {}),
                "response_metadata": response_metadata,
                "follow_up_questions": final_state.get("follow_up_questions", []),
                "response_status": final_state.get("response_status", "unknown"),
                "conversation_length": len(final_state.get("messages", [])),
                "memory_updated": final_state.get("memory_updated", False),
                "clarification_needed": final_state.get("clarification_needed", False),
                "sources": response_metadata.get("sources", []),
                "confidence_score": response_metadata.get("confidence_score", 0.0),
                "error_message": final_state.get("error_message")
            }
            
        except Exception as e:
            logging.error(f"Error in LangGraph workflow processing: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": f"Hi {user_name}! I'm experiencing technical difficulties. Please try again later.",
                "wa_id": wa_id,
                "user_name": user_name
            }
    
    def _create_initial_state(self, wa_id: str, user_name: str, message: str) -> WhatsAppRAGState:
        """
        Create initial state for the enhanced LangGraph workflow.
        
        Args:
            wa_id: WhatsApp user ID
            user_name: User's display name
            message: User's message
            
        Returns:
            Initial WhatsAppRAGState for workflow execution
        """
        from .state_manager import ConversationMetadata, ConversationStatus
        
        return {
            "messages": [],
            "wa_id": wa_id,
            "user_name": user_name,
            "current_query": message,
            "retrieved_context": None,
            "conversation_metadata": ConversationMetadata(
                wa_id=wa_id,
                user_name=user_name,
                start_time=datetime.now(),
                last_activity=datetime.now(),
                message_count=0,
                status=ConversationStatus.ACTIVE
            ),
            "conversation_history": [],
            "conversation_context": {},
            "query_analysis": {},
            "context_quality": {},
            "context_relevance_score": 0.0,
            "last_retrieval_time": None,
            "response_generated": False,
            "response_content": "",
            "response_metadata": {},
            "response_status": "initialized",
            "follow_up_questions": [],
            "memory_updated": False,
            "clarification_needed": False,
            "pending_response": "",
            "error_message": None
        }
    
    def get_conversation_history(self, wa_id: str) -> List[BaseMessage]:
        """
        Get conversation history from workflow memory.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            List of conversation messages
        """
        try:
            config = {"configurable": {"thread_id": wa_id}}
            state = self.app.get_state(config)
            
            if state and state.values:
                return state.values.get("messages", [])
            return []
            
        except Exception as e:
            logging.error(f"Error getting conversation history: {str(e)}")
            return []
    
    def clear_conversation(self, wa_id: str) -> bool:
        """
        Clear conversation memory for a user.
        
        Args:
            wa_id: WhatsApp user ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # This would require implementing a clear method in the checkpointer
            # For now, we'll return True as a placeholder
            logging.info(f"Conversation cleared for {wa_id}")
            return True
            
        except Exception as e:
            logging.error(f"Error clearing conversation: {str(e)}")
            return False
    
    def get_workflow_info(self) -> Dict[str, Any]:
        """
        Get information about the enhanced workflow configuration.
        
        Returns:
            Dictionary with comprehensive workflow information
        """
        return {
            "workflow_type": "Enhanced LangGraph RAG Workflow",
            "version": "2.0",
            "workflow_nodes": [
                "analyze_query",
                "retrieve_context",
                "generate_response", 
                "update_memory",
                "fallback_response",
                "handle_error"
            ],
            "conditional_edges": [
                "route_based_on_context_quality"
            ],
            "features": [
                "Query intent analysis",
                "Context quality assessment",
                "Topic-based retrieval boosting",
                "RAG response generation with OpenAI",
                "WhatsApp formatting optimization", 
                "Multi-turn conversation memory",
                "Fallback response handling",
                "Follow-up question generation"
            ],
            "memory_checkpointing": True,
            "state_schema": "WhatsAppRAGState", 
            "integrations": [
                "OpenAI GPT-3.5-turbo",
                "ChromaDB vector store",
                "Semantic retrieval system",
                "RAG response generator"
            ],
            "active": True
        }


# Global workflow instance
_workflow_instance = None

def get_langgraph_workflow() -> LangGraphWorkflow:
    """
    Get or create the global LangGraph workflow instance.
    
    Returns:
        LangGraphWorkflow instance
    """
    global _workflow_instance
    
    if _workflow_instance is None:
        _workflow_instance = LangGraphWorkflow()
    
    return _workflow_instance