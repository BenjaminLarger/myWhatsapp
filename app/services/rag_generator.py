import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import os
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .retriever import RetrievalResult, get_semantic_retriever


@dataclass
class RAGResponse:
    """Data class for RAG-generated responses with metadata."""
    response: str
    context_used: List[RetrievalResult]
    context_relevance_score: float
    response_type: str  # "contextual", "fallback", "clarification"
    sources: List[str]
    generation_time: datetime
    word_count: int
    confidence_score: float


class RAGResponseGenerator:
    """
    Response generation service for the Airbnb FAQ RAG system.
    Handles LLM integration with retrieved context, prompt engineering,
    and response post-processing for WhatsApp format.
    """
    
    def __init__(self, 
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.3,
                 max_tokens: int = 500,
                 min_context_score: float = 0.6):
        """
        Initialize the RAG response generator.
        
        Args:
            model_name: OpenAI model to use for generation
            temperature: Generation temperature (0.0-1.0)
            max_tokens: Maximum response length
            min_context_score: Minimum score to use contextual response
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.min_context_score = min_context_score
        
        # Initialize retriever
        self.retriever = get_semantic_retriever()
        
        # Initialize OpenAI chat model
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Create prompt templates
        self.contextual_prompt = self._create_contextual_prompt()
        self.fallback_prompt = self._create_fallback_prompt()
        self.clarification_prompt = self._create_clarification_prompt()
        
        logging.info(f"RAGResponseGenerator initialized with model={model_name}, temp={temperature}")
    
    def generate_response(self, 
                         query: str, 
                         user_name: str = "Guest",
                         conversation_history: Optional[List[Dict[str, str]]] = None) -> RAGResponse:
        """
        Generate a response for a user query using RAG.
        
        Args:
            query: User's question
            user_name: User's name for personalization
            conversation_history: Previous conversation context
            
        Returns:
            RAGResponse with generated answer and metadata
        """
        try:
            start_time = datetime.now()
            
            # Step 1: Retrieve relevant context
            context_results, formatted_context = self.retriever.retrieve_with_context_window(query)
            
            if not context_results:
                return self._generate_fallback_response(query, user_name, start_time)
            
            # Step 2: Assess context quality
            max_score = max(result.score for result in context_results) if context_results else 0.0
            avg_score = sum(result.score for result in context_results) / len(context_results) if context_results else 0.0
            
            # Step 3: Generate appropriate response based on context quality
            if max_score >= self.min_context_score:
                response = self._generate_contextual_response(
                    query, user_name, formatted_context, context_results, conversation_history
                )
                response_type = "contextual"
                confidence_score = min(max_score * 1.2, 1.0)  # Boost confidence for good context
            elif max_score >= 0.4:  # Partial match - ask for clarification
                response = self._generate_clarification_response(
                    query, user_name, context_results, conversation_history
                )
                response_type = "clarification" 
                confidence_score = max_score
            else:
                return self._generate_fallback_response(query, user_name, start_time)
            
            # Step 4: Post-process for WhatsApp format
            formatted_response = self._format_for_whatsapp(response)
            
            # Step 5: Extract sources
            sources = list(set(result.source for result in context_results))
            
            generation_time = datetime.now()
            
            return RAGResponse(
                response=formatted_response,
                context_used=context_results,
                context_relevance_score=avg_score,
                response_type=response_type,
                sources=sources,
                generation_time=generation_time,
                word_count=len(formatted_response.split()),
                confidence_score=confidence_score
            )
            
        except Exception as e:
            logging.error(f"Error generating RAG response: {str(e)}")
            return self._generate_error_response(query, user_name, str(e))
    
    def _generate_contextual_response(self, 
                                    query: str, 
                                    user_name: str, 
                                    context: str,
                                    context_results: List[RetrievalResult],
                                    conversation_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Generate response using retrieved context."""
        try:
            # Prepare conversation history for context
            history_context = ""
            if conversation_history:
                recent_messages = conversation_history[-3:]  # Last 3 exchanges
                history_parts = []
                for msg in recent_messages:
                    if msg.get("type") == "human":
                        history_parts.append(f"User: {msg['content']}")
                    elif msg.get("type") == "ai":
                        history_parts.append(f"Assistant: {msg['content']}")
                if history_parts:
                    history_context = "\n".join(history_parts)
            
            # Format the prompt
            messages = self.contextual_prompt.format_messages(
                user_name=user_name,
                query=query,
                context=context,
                conversation_history=history_context or "No previous conversation."
            )
            
            # Generate response
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            logging.error(f"Error in contextual response generation: {str(e)}")
            return f"Hi {user_name}! I found some information about your question, but had trouble processing it. Could you try asking in a different way?"
    
    def _generate_fallback_response(self, 
                                  query: str, 
                                  user_name: str, 
                                  start_time: datetime) -> RAGResponse:
        """Generate fallback response when no relevant context is found."""
        try:
            messages = self.fallback_prompt.format_messages(
                user_name=user_name,
                query=query
            )
            
            response = self.llm.invoke(messages)
            formatted_response = self._format_for_whatsapp(response.content.strip())
            
            return RAGResponse(
                response=formatted_response,
                context_used=[],
                context_relevance_score=0.0,
                response_type="fallback",
                sources=[],
                generation_time=datetime.now(),
                word_count=len(formatted_response.split()),
                confidence_score=0.2
            )
            
        except Exception as e:
            logging.error(f"Error in fallback response generation: {str(e)}")
            return self._generate_error_response(query, user_name, str(e))
    
    def _generate_clarification_response(self, 
                                       query: str, 
                                       user_name: str,
                                       context_results: List[RetrievalResult],
                                       conversation_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Generate clarification request when context is partially relevant."""
        try:
            # Extract potential topics from partial matches
            topics = []
            for result in context_results[:2]:  # Top 2 results
                text_lower = result.text.lower()
                if "check-in" in text_lower or "arrival" in text_lower:
                    topics.append("check-in procedures")
                if "wifi" in text_lower or "internet" in text_lower:
                    topics.append("WiFi information")
                if "parking" in text_lower:
                    topics.append("parking details")
                if "checkout" in text_lower or "departure" in text_lower:
                    topics.append("checkout procedures")
                if "kitchen" in text_lower or "cooking" in text_lower:
                    topics.append("kitchen facilities")
            
            topics = list(set(topics))  # Remove duplicates
            
            messages = self.clarification_prompt.format_messages(
                user_name=user_name,
                query=query,
                suggested_topics=", ".join(topics) if topics else "check-in, WiFi, parking, checkout"
            )
            
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            logging.error(f"Error in clarification response generation: {str(e)}")
            return f"Hi {user_name}! I'm not quite sure what you're looking for. Could you be more specific? You can ask about check-in, WiFi, parking, checkout, or house rules."
    
    def _generate_error_response(self, query: str, user_name: str, error: str) -> RAGResponse:
        """Generate error response when something goes wrong."""
        error_response = f"Hi {user_name}! I'm having some technical difficulties right now. Please try asking your question again in a moment."
        
        return RAGResponse(
            response=error_response,
            context_used=[],
            context_relevance_score=0.0,
            response_type="error",
            sources=[],
            generation_time=datetime.now(),
            word_count=len(error_response.split()),
            confidence_score=0.0
        )
    
    def _format_for_whatsapp(self, response: str) -> str:
        """
        Format response for WhatsApp delivery.
        
        Args:
            response: Raw LLM response
            
        Returns:
            WhatsApp-formatted response
        """
        # Remove excessive formatting that doesn't work well in WhatsApp
        formatted = response.replace("**", "*")  # Convert bold markdown
        formatted = formatted.replace("__", "_")  # Convert italics
        
        # Ensure line breaks are WhatsApp-friendly
        formatted = formatted.replace("\n\n\n", "\n\n")  # Reduce triple line breaks
        
        # Add emoji for better engagement (but keep it professional)
        if "check-in" in formatted.lower():
            formatted = "🏠 " + formatted
        elif "wifi" in formatted.lower():
            formatted = "📶 " + formatted
        elif "parking" in formatted.lower():
            formatted = "🚗 " + formatted
        elif "checkout" in formatted.lower():
            formatted = "👋 " + formatted
        elif "kitchen" in formatted.lower():
            formatted = "🍳 " + formatted
        else:
            formatted = "ℹ️ " + formatted
        
        # Ensure response isn't too long for WhatsApp
        max_length = 1600  # WhatsApp message limit
        if len(formatted) > max_length:
            truncated = formatted[:max_length - 50]
            last_sentence = truncated.rfind(".")
            if last_sentence > max_length - 200:  # Keep if reasonably close
                formatted = truncated[:last_sentence + 1] + "\n\n*Ask me for more details if needed!*"
            else:
                formatted = truncated + "...\n\n*Ask me for more details!*"
        
        return formatted
    
    def _create_contextual_prompt(self) -> ChatPromptTemplate:
        """Create prompt template for contextual responses."""
        system_message = SystemMessage(content="""
You are a helpful Airbnb assistant providing information about a specific property. 
Your responses should be:
- Friendly and welcoming, using the guest's name
- Accurate based on the provided context
- Concise but complete (aim for 1-3 paragraphs)
- Professional yet conversational
- Specific to the question asked

If the context doesn't fully answer the question, acknowledge what you can answer and suggest how they might get the complete information.

Always end with a helpful offer to answer more questions.
""".strip())
        
        human_template = """
Guest Name: {user_name}
Question: {query}

Relevant Information from Airbnb FAQ:
{context}

Previous Conversation (if any):
{conversation_history}

Please provide a helpful response based on the information above.
"""
        
        return ChatPromptTemplate.from_messages([
            system_message,
            ("human", human_template)
        ])
    
    def _create_fallback_prompt(self) -> ChatPromptTemplate:
        """Create prompt template for fallback responses."""
        system_message = SystemMessage(content="""
You are a helpful Airbnb assistant. The user has asked a question but you don't have specific information about it in your knowledge base. 

Your response should:
- Acknowledge their question politely
- Explain that you don't have that specific information
- Suggest common topics you can help with (check-in, WiFi, parking, checkout, house rules, kitchen facilities)
- Encourage them to rephrase or ask about something else
- Remain helpful and friendly

Keep the response concise and encouraging.
""".strip())
        
        human_template = """
Guest Name: {user_name}
Question: {query}

Please provide a helpful fallback response since no relevant information was found.
"""
        
        return ChatPromptTemplate.from_messages([
            system_message,
            ("human", human_template)
        ])
    
    def _create_clarification_prompt(self) -> ChatPromptTemplate:
        """Create prompt template for clarification requests."""
        system_message = SystemMessage(content="""
You are a helpful Airbnb assistant. The user has asked a question that partially matches some information you have, but you need clarification to provide the best answer.

Your response should:
- Acknowledge their question
- Mention that you have some related information
- Ask for clarification about what specifically they want to know
- Provide 2-3 specific examples of what you can help with
- Keep it friendly and encouraging

Be conversational and helpful.
""".strip())
        
        human_template = """
Guest Name: {user_name}
Question: {query}
Topics I might be able to help with: {suggested_topics}

Please ask for clarification in a helpful way.
"""
        
        return ChatPromptTemplate.from_messages([
            system_message,
            ("human", human_template)
        ])
    
    def generate_follow_up_questions(self, 
                                   response: RAGResponse, 
                                   original_query: str) -> List[str]:
        """
        Generate follow-up questions based on the response and context.
        
        Args:
            response: Generated RAG response
            original_query: Original user query
            
        Returns:
            List of suggested follow-up questions
        """
        try:
            follow_ups = []
            
            # Analyze the context used in the response
            for result in response.context_used[:2]:  # Top 2 context pieces
                text_lower = result.text.lower()
                
                if "check-in" in text_lower and "check-in" not in original_query.lower():
                    follow_ups.append("What time is check-in?")
                
                if "wifi" in text_lower and "wifi" not in original_query.lower():
                    follow_ups.append("How do I connect to WiFi?")
                
                if "parking" in text_lower and "parking" not in original_query.lower():
                    follow_ups.append("Where can I park?")
                
                if "checkout" in text_lower and "checkout" not in original_query.lower():
                    follow_ups.append("What time is checkout?")
                
                if "kitchen" in text_lower and "kitchen" not in original_query.lower():
                    follow_ups.append("What kitchen facilities are available?")
            
            # Add some general helpful questions if we don't have specific ones
            if not follow_ups:
                follow_ups = [
                    "How do I check in?",
                    "What are the WiFi details?",
                    "Where can I park?"
                ]
            
            return follow_ups[:3]  # Return top 3
            
        except Exception as e:
            logging.error(f"Error generating follow-up questions: {str(e)}")
            return ["How do I check in?", "What's the WiFi password?", "Where can I park?"]


# Global generator instance
_rag_generator_instance = None

def get_rag_generator() -> RAGResponseGenerator:
    """
    Get or create the global RAG response generator instance.
    
    Returns:
        RAGResponseGenerator instance
    """
    global _rag_generator_instance
    
    if _rag_generator_instance is None:
        _rag_generator_instance = RAGResponseGenerator()
    
    return _rag_generator_instance

def quick_generate_response(query: str, user_name: str = "Guest") -> str:
    """
    Quick response generation function that returns just the response text.
    
    Args:
        query: User query
        user_name: User's name for personalization
        
    Returns:
        Generated response string
    """
    generator = get_rag_generator()
    rag_response = generator.generate_response(query, user_name)
    return rag_response.response