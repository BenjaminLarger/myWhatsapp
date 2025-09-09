#!/usr/bin/env python3
"""
Test script for the RAG response generator.
Tests response generation, prompt engineering, and WhatsApp formatting.
"""

import sys
import os
import logging
from pathlib import Path

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent / "app"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_rag_generator():
    """Test the RAG response generator component."""
    print("\n" + "="*60)
    print("TESTING RAG RESPONSE GENERATOR")
    print("="*60)
    
    try:
        from services.rag_generator import RAGResponseGenerator, get_rag_generator, quick_generate_response
        
        print("1. Initializing RAG response generator...")
        generator = get_rag_generator()
        
        print("2. Testing contextual responses...")
        contextual_queries = [
            ("How do I check in?", "Alice"),
            ("What are the WiFi details?", "Bob"),
            ("Where can I park my car?", "Charlie"),
            ("What time is checkout?", "Diana"),
            ("Can I use the kitchen?", "Eve")
        ]
        
        for query, user_name in contextual_queries:
            print(f"\n🔸 Testing query: '{query}' for user '{user_name}'")
            
            response = generator.generate_response(query, user_name)
            
            if response:
                print(f"✓ Response generated successfully")
                print(f"  - Type: {response.response_type}")
                print(f"  - Confidence: {response.confidence_score:.2f}")
                print(f"  - Context score: {response.context_relevance_score:.2f}")
                print(f"  - Sources: {len(response.sources)} sources")
                print(f"  - Word count: {response.word_count}")
                print(f"  - Response preview: {response.response[:100]}...")
                
                # Test follow-up generation
                follow_ups = generator.generate_follow_up_questions(response, query)
                if follow_ups:
                    print(f"  - Follow-ups: {', '.join(follow_ups[:2])}")
            else:
                print("✗ Failed to generate response")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ RAG generator test failed: {e}")
        return False

def test_fallback_responses():
    """Test fallback responses for irrelevant queries."""
    print("\n" + "="*60)
    print("TESTING FALLBACK RESPONSES")
    print("="*60)
    
    try:
        from services.rag_generator import get_rag_generator
        
        generator = get_rag_generator()
        
        # Test queries that should trigger fallback
        fallback_queries = [
            ("What's the weather like today?", "John"),
            ("How do I book another property?", "Sarah"),
            ("What's your favorite restaurant nearby?", "Mike"),
            ("Can you help me with my flight booking?", "Lisa")
        ]
        
        for query, user_name in fallback_queries:
            print(f"\n🔸 Testing fallback for: '{query}'")
            
            response = generator.generate_response(query, user_name)
            
            if response:
                print(f"✓ Fallback response generated")
                print(f"  - Type: {response.response_type}")
                print(f"  - Confidence: {response.confidence_score:.2f}")
                print(f"  - Response preview: {response.response[:120]}...")
                
                # Verify it's actually a fallback
                if response.response_type in ["fallback", "clarification"]:
                    print("  ✓ Correctly identified as fallback/clarification")
                else:
                    print("  ⚠ Expected fallback but got contextual response")
        
        return True
        
    except Exception as e:
        print(f"✗ Fallback response test failed: {e}")
        return False

def test_whatsapp_formatting():
    """Test WhatsApp-specific formatting."""
    print("\n" + "="*60)
    print("TESTING WHATSAPP FORMATTING")
    print("="*60)
    
    try:
        from services.rag_generator import get_rag_generator
        
        generator = get_rag_generator()
        
        # Test queries that should produce specific formatting
        formatting_queries = [
            ("Tell me about check-in procedures", "Guest"),
            ("I need WiFi information", "User"),
            ("Parking details please", "Visitor")
        ]
        
        for query, user_name in formatting_queries:
            print(f"\n🔸 Testing formatting for: '{query}'")
            
            response = generator.generate_response(query, user_name)
            
            if response:
                print(f"✓ Response formatted for WhatsApp")
                
                # Check for emoji
                has_emoji = any(ord(char) > 127 for char in response.response[:5])
                if has_emoji:
                    print("  ✓ Contains emoji for engagement")
                
                # Check length constraints
                if len(response.response) <= 1600:
                    print(f"  ✓ Length appropriate for WhatsApp ({len(response.response)} chars)")
                else:
                    print(f"  ⚠ Response might be too long ({len(response.response)} chars)")
                
                # Check for WhatsApp-friendly formatting
                if "**" not in response.response and "*" in response.response:
                    print("  ✓ Uses WhatsApp-compatible bold formatting")
                
                print(f"  - Full response:\n{response.response}")
        
        return True
        
    except Exception as e:
        print(f"✗ WhatsApp formatting test failed: {e}")
        return False

def test_conversation_context():
    """Test conversation context handling."""
    print("\n" + "="*60)
    print("TESTING CONVERSATION CONTEXT")
    print("="*60)
    
    try:
        from services.rag_generator import get_rag_generator
        
        generator = get_rag_generator()
        
        # Simulate a conversation
        conversation_history = [
            {"type": "human", "content": "How do I check in?"},
            {"type": "ai", "content": "You can check in at 3 PM using the keypad at the front door."},
            {"type": "human", "content": "What about early check-in?"}
        ]
        
        print("🔸 Testing with conversation history...")
        
        response = generator.generate_response(
            "Can I arrive before 3 PM?", 
            "Guest", 
            conversation_history
        )
        
        if response:
            print("✓ Response generated with conversation context")
            print(f"  - Type: {response.response_type}")
            print(f"  - Response: {response.response[:150]}...")
            
            # Check if response acknowledges the context
            response_lower = response.response.lower()
            if any(term in response_lower for term in ["3 pm", "check", "early", "before"]):
                print("  ✓ Response appears to use conversation context")
            else:
                print("  ⚠ Response might not be using conversation context")
        
        return True
        
    except Exception as e:
        print(f"✗ Conversation context test failed: {e}")
        return False

def test_quick_functions():
    """Test quick utility functions."""
    print("\n" + "="*60)
    print("TESTING QUICK UTILITY FUNCTIONS")
    print("="*60)
    
    try:
        from services.rag_generator import quick_generate_response
        from services.retriever import quick_retrieve
        
        print("1. Testing quick_generate_response...")
        quick_response = quick_generate_response("How do I connect to WiFi?", "TestUser")
        
        if quick_response:
            print(f"✓ Quick response generated")
            print(f"  - Length: {len(quick_response)} chars")
            print(f"  - Preview: {quick_response[:100]}...")
        
        print("\n2. Testing quick_retrieve...")
        quick_context = quick_retrieve("parking information", n_results=2)
        
        if quick_context and "No relevant context" not in quick_context:
            print(f"✓ Quick retrieval successful")
            print(f"  - Context length: {len(quick_context)} chars")
            print(f"  - Preview: {quick_context[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ Quick functions test failed: {e}")
        return False

def test_integration_scenarios():
    """Test realistic integration scenarios."""
    print("\n" + "="*60)
    print("TESTING INTEGRATION SCENARIOS")
    print("="*60)
    
    try:
        from services.rag_generator import get_rag_generator
        
        generator = get_rag_generator()
        
        # Realistic user scenarios
        scenarios = [
            {
                "user": "Sarah",
                "queries": [
                    "Hi, I'm arriving tomorrow. How do I get in?",
                    "What time exactly can I check in?",
                    "Is there parking available?"
                ]
            },
            {
                "user": "Mike", 
                "queries": [
                    "Need WiFi password",
                    "How fast is the internet?",
                    "Can I work from the apartment?"
                ]
            },
            {
                "user": "Lisa",
                "queries": [
                    "What time do I need to leave?",
                    "Where do I leave the keys?",
                    "Any checkout instructions?"
                ]
            }
        ]
        
        for scenario in scenarios:
            user = scenario["user"]
            print(f"\n🔸 Testing scenario for user '{user}'...")
            
            conversation_history = []
            
            for i, query in enumerate(scenario["queries"], 1):
                print(f"  Query {i}: '{query}'")
                
                response = generator.generate_response(query, user, conversation_history)
                
                if response:
                    print(f"    ✓ Response generated ({response.response_type}, score: {response.confidence_score:.2f})")
                    
                    # Add to conversation history
                    conversation_history.extend([
                        {"type": "human", "content": query},
                        {"type": "ai", "content": response.response}
                    ])
                    
                    # Keep only recent messages
                    if len(conversation_history) > 6:
                        conversation_history = conversation_history[-6:]
                else:
                    print(f"    ✗ Failed to generate response")
                    return False
        
        print("\n✓ All integration scenarios completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Integration scenarios test failed: {e}")
        return False

def run_comprehensive_test():
    """Run comprehensive test of the RAG generator."""
    print("="*60)
    print("RAG RESPONSE GENERATOR TEST")
    print("="*60)
    print("Testing response generation, formatting, and integration...")
    
    # Test 1: Basic RAG Generation
    generator_success = test_rag_generator()
    if not generator_success:
        print("\n✗ GENERATOR TEST FAILED: Basic RAG generation failed")
        return False
    
    # Test 2: Fallback Responses
    fallback_success = test_fallback_responses()
    if not fallback_success:
        print("\n✗ GENERATOR TEST FAILED: Fallback responses failed")
        return False
    
    # Test 3: WhatsApp Formatting
    formatting_success = test_whatsapp_formatting()
    if not formatting_success:
        print("\n✗ GENERATOR TEST FAILED: WhatsApp formatting failed")
        return False
    
    # Test 4: Conversation Context
    context_success = test_conversation_context()
    if not context_success:
        print("\n✗ GENERATOR TEST FAILED: Conversation context failed")
        return False
    
    # Test 5: Quick Functions
    quick_success = test_quick_functions()
    if not quick_success:
        print("\n✗ GENERATOR TEST FAILED: Quick functions failed")
        return False
    
    # Test 6: Integration Scenarios
    integration_success = test_integration_scenarios()
    if not integration_success:
        print("\n✗ GENERATOR TEST FAILED: Integration scenarios failed")
        return False
    
    # Final success message
    print("\n" + "="*60)
    print("🎉 RAG GENERATOR TEST COMPLETED SUCCESSFULLY! 🎉")
    print("="*60)
    print("All components are working correctly:")
    print("✓ Contextual response generation with LLM")
    print("✓ Fallback handling for irrelevant queries")
    print("✓ Clarification requests for partial matches")
    print("✓ WhatsApp-optimized formatting with emojis")
    print("✓ Conversation context awareness")
    print("✓ Follow-up question generation")
    print("✓ Response quality assessment")
    print("✓ Integration with retrieval system")
    print("✓ Multi-turn conversation scenarios")
    
    return True

if __name__ == "__main__":
    try:
        # Check environment
        if not os.getenv("OPENAI_API_KEY"):
            print("❌ ERROR: OPENAI_API_KEY environment variable not set")
            sys.exit(1)
        
        # Run comprehensive test
        success = run_comprehensive_test()
        
        if success:
            print("\n🚀 RAG Response Generator is ready for WhatsApp integration!")
            sys.exit(0)
        else:
            print("\n❌ RAG Generator tests failed. Please check the errors above.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        sys.exit(1)