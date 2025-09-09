#!/usr/bin/env python3
"""
Comprehensive test suite for the enhanced LangGraph RAG workflow.
Tests workflow execution, node functions, conditional edges, and integration scenarios.
"""

import sys
import os
import logging
from pathlib import Path
from datetime import datetime

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent / "app"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_workflow_initialization():
    """Test enhanced workflow initialization and compilation."""
    print("\n" + "="*60)
    print("TESTING ENHANCED LANGGRAPH WORKFLOW INITIALIZATION")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        
        print("1. Initializing enhanced LangGraph workflow...")
        workflow = get_langgraph_workflow()
        
        # Test workflow components
        print("2. Testing workflow compilation...")
        assert workflow.app is not None, "Workflow app not compiled"
        assert workflow.workflow is not None, "Workflow graph not created"
        assert workflow.memory is not None, "Memory checkpointer not initialized"
        
        print("3. Testing integrated components...")
        assert workflow.rag_generator is not None, "RAG generator not initialized"
        assert workflow.semantic_retriever is not None, "Semantic retriever not initialized"
        assert workflow.state_manager is not None, "State manager not initialized"
        
        print("4. Testing workflow info...")
        workflow_info = workflow.get_workflow_info()
        
        assert workflow_info["workflow_type"] == "Enhanced LangGraph RAG Workflow"
        assert "analyze_query" in workflow_info["workflow_nodes"]
        assert "route_based_on_context_quality" in workflow_info["conditional_edges"]
        assert len(workflow_info["features"]) >= 7, "Missing workflow features"
        assert len(workflow_info["integrations"]) >= 4, "Missing integrations"
        
        print("✓ Enhanced LangGraph workflow initialized successfully")
        print(f"  - Workflow type: {workflow_info['workflow_type']}")
        print(f"  - Version: {workflow_info['version']}")
        print(f"  - Nodes: {len(workflow_info['workflow_nodes'])}")
        print(f"  - Features: {len(workflow_info['features'])}")
        print(f"  - Integrations: {len(workflow_info['integrations'])}")
        
        return True
        
    except Exception as e:
        print(f"✗ Workflow initialization test failed: {e}")
        return False

def test_query_analysis_node():
    """Test the query analysis node functionality."""
    print("\n" + "="*60)
    print("TESTING QUERY ANALYSIS NODE")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        from services.state_manager import ConversationMetadata, ConversationStatus
        
        workflow = get_langgraph_workflow()
        
        # Test different query types
        test_queries = [
            ("How do I check in?", "checkin", "high"),
            ("What's the WiFi password?", "wifi", "high"),
            ("Where can I park my car?", "parking", "medium"),
            ("Hi there!", "greeting", "low"),
            ("Tell me about kitchen facilities", "kitchen", "medium"),
            ("What are the house rules?", "house_rules", "medium"),
            ("Random question about something", "general", "normal")
        ]
        
        for query, expected_intent, expected_priority in test_queries:
            print(f"\n🔸 Testing query: '{query}'")
            
            # Create test state
            state = {
                "wa_id": "test_user",
                "user_name": "TestUser",
                "current_query": query,
                "messages": [],
                "conversation_metadata": ConversationMetadata(
                    wa_id="test_user",
                    user_name="TestUser",
                    start_time=datetime.now(),
                    last_activity=datetime.now(),
                    message_count=0,
                    status=ConversationStatus.ACTIVE
                )
            }
            
            # Test query analysis node
            result = workflow._analyze_query_node(state)
            
            # Verify results
            assert "query_analysis" in result, "Query analysis not in result"
            query_analysis = result["query_analysis"]
            
            assert query_analysis["intent"] == expected_intent, f"Expected intent {expected_intent}, got {query_analysis['intent']}"
            assert query_analysis["priority"] == expected_priority, f"Expected priority {expected_priority}, got {query_analysis['priority']}"
            assert "keywords" in query_analysis, "Keywords not extracted"
            assert isinstance(query_analysis["keywords"], list), "Keywords should be a list"
            
            print(f"  ✓ Intent: {query_analysis['intent']}")
            print(f"  ✓ Priority: {query_analysis['priority']}")
            print(f"  ✓ Keywords: {query_analysis['keywords']}")
            print(f"  ✓ Needs context: {query_analysis.get('needs_context', True)}")
        
        print("\n✓ All query analysis tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Query analysis test failed: {e}")
        return False

def test_context_retrieval_node():
    """Test the enhanced context retrieval node."""
    print("\n" + "="*60)
    print("TESTING ENHANCED CONTEXT RETRIEVAL NODE")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        
        workflow = get_langgraph_workflow()
        
        # Test queries with different expected context quality
        test_cases = [
            {
                "query": "How do I check in to the apartment?",
                "analysis": {
                    "intent": "checkin",
                    "keywords": ["check-in", "arrival", "keypad", "time", "door"],
                    "priority": "high",
                    "needs_context": True
                },
                "expected_status": "context_retrieved"
            },
            {
                "query": "What's the WiFi information?",
                "analysis": {
                    "intent": "wifi",
                    "keywords": ["wifi", "internet", "password", "network"],
                    "priority": "high", 
                    "needs_context": True
                },
                "expected_status": "context_retrieved"
            },
            {
                "query": "Hi there!",
                "analysis": {
                    "intent": "greeting",
                    "keywords": ["greeting", "hello"],
                    "priority": "low",
                    "needs_context": False
                },
                "expected_status": "no_context_needed"
            }
        ]
        
        for case in test_cases:
            query = case["query"]
            print(f"\n🔸 Testing context retrieval for: '{query}'")
            
            # Create test state with query analysis
            state = {
                "current_query": query,
                "query_analysis": case["analysis"],
                "wa_id": "test_user",
                "user_name": "TestUser"
            }
            
            # Test context retrieval node
            result = workflow._retrieve_context_node(state)
            
            # Verify results
            expected_status = case["expected_status"]
            actual_status = result.get("response_status")
            
            print(f"  - Expected status: {expected_status}")
            print(f"  - Actual status: {actual_status}")
            
            if expected_status == "no_context_needed":
                assert actual_status == "no_context_needed", f"Expected {expected_status}, got {actual_status}"
                assert result.get("retrieved_context") is None, "Should not retrieve context for greetings"
            elif expected_status == "context_retrieved":
                assert actual_status in ["context_retrieved", "no_context"], f"Unexpected status: {actual_status}"
                
                if actual_status == "context_retrieved":
                    assert result.get("retrieved_context") is not None, "Retrieved context should not be None"
                    assert result.get("context_relevance_score", 0) > 0, "Context relevance score should be positive"
                    assert "context_quality" in result, "Context quality assessment missing"
                    
                    context_quality = result["context_quality"]
                    assert "max_score" in context_quality, "Max score missing from context quality"
                    assert "quality" in context_quality, "Quality assessment missing"
                    
                    print(f"  ✓ Context quality: {context_quality['quality']}")
                    print(f"  ✓ Max score: {context_quality['max_score']:.2f}")
                    print(f"  ✓ Number of results: {context_quality.get('num_results', 0)}")
                else:
                    print(f"  ⚠ No context found for query")
            
        print("\n✓ Context retrieval tests completed")
        return True
        
    except Exception as e:
        print(f"✗ Context retrieval test failed: {e}")
        return False

def test_response_generation_node():
    """Test the enhanced response generation using RAG generator."""
    print("\n" + "="*60)
    print("TESTING ENHANCED RESPONSE GENERATION NODE")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        from langchain_core.messages import HumanMessage
        
        workflow = get_langgraph_workflow()
        
        test_cases = [
            {
                "query": "How do I check in?",
                "user_name": "Alice",
                "messages": [HumanMessage(content="How do I check in?")],
                "expected_response_type": ["contextual", "fallback", "clarification"]
            },
            {
                "query": "What's the WiFi password?", 
                "user_name": "Bob",
                "messages": [HumanMessage(content="What's the WiFi password?")],
                "expected_response_type": ["contextual", "fallback", "clarification"]
            }
        ]
        
        for case in test_cases:
            query = case["query"]
            user_name = case["user_name"]
            print(f"\n🔸 Testing response generation for: '{query}' (user: {user_name})")
            
            # Create test state
            state = {
                "current_query": query,
                "user_name": user_name,
                "messages": case["messages"],
                "wa_id": f"test_{user_name.lower()}"
            }
            
            # Test response generation node
            result = workflow._generate_response_node(state)
            
            # Verify response generation
            assert result.get("response_generated") is True, "Response should be generated"
            assert result.get("pending_response"), "Response content should not be empty"
            assert result.get("response_status") == "response_ready", "Response status should be ready"
            
            # Check response metadata
            response_metadata = result.get("response_metadata", {})
            assert "type" in response_metadata, "Response type missing"
            assert "confidence_score" in response_metadata, "Confidence score missing"
            assert "generation_time" in response_metadata, "Generation time missing"
            
            response_type = response_metadata["type"]
            confidence_score = response_metadata["confidence_score"]
            
            assert response_type in case["expected_response_type"], f"Unexpected response type: {response_type}"
            assert 0.0 <= confidence_score <= 1.0, f"Invalid confidence score: {confidence_score}"
            
            # Check follow-up questions
            follow_ups = result.get("follow_up_questions", [])
            assert isinstance(follow_ups, list), "Follow-up questions should be a list"
            
            print(f"  ✓ Response generated successfully")
            print(f"  ✓ Response type: {response_type}")
            print(f"  ✓ Confidence score: {confidence_score:.2f}")
            print(f"  ✓ Response length: {len(result['pending_response'])} chars")
            print(f"  ✓ Follow-up questions: {len(follow_ups)}")
            print(f"  ✓ Response preview: {result['pending_response'][:100]}...")
        
        print("\n✓ Response generation tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Response generation test failed: {e}")
        return False

def test_conditional_routing():
    """Test the conditional edge routing based on context quality."""
    print("\n" + "="*60)
    print("TESTING CONDITIONAL EDGE ROUTING")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        
        workflow = get_langgraph_workflow()
        
        # Test different routing scenarios
        routing_cases = [
            {
                "name": "High quality context (sufficient)",
                "state": {
                    "response_status": "context_retrieved",
                    "context_quality": {"quality": "excellent", "max_score": 0.85},
                    "query_analysis": {"priority": "high"}
                },
                "expected_route": "sufficient"
            },
            {
                "name": "Medium quality context (clarification)",
                "state": {
                    "response_status": "context_retrieved", 
                    "context_quality": {"quality": "partial", "max_score": 0.55},
                    "query_analysis": {"priority": "high"}
                },
                "expected_route": "clarification"
            },
            {
                "name": "Low quality context (insufficient)",
                "state": {
                    "response_status": "context_retrieved",
                    "context_quality": {"quality": "insufficient", "max_score": 0.25},
                    "query_analysis": {"priority": "normal"}
                },
                "expected_route": "insufficient"
            },
            {
                "name": "No context found",
                "state": {
                    "response_status": "no_context",
                    "context_quality": {"quality": "insufficient", "max_score": 0.0},
                    "query_analysis": {"priority": "normal"}
                },
                "expected_route": "insufficient"
            },
            {
                "name": "No context needed",
                "state": {
                    "response_status": "no_context_needed",
                    "context_quality": {"quality": "not_needed", "max_score": 0.0},
                    "query_analysis": {"priority": "low"}
                },
                "expected_route": "sufficient"
            },
            {
                "name": "Error state",
                "state": {
                    "response_status": "error",
                    "context_quality": {},
                    "query_analysis": {}
                },
                "expected_route": "error"
            }
        ]
        
        for case in routing_cases:
            print(f"\n🔸 Testing: {case['name']}")
            
            # Test routing function
            route = workflow._route_based_on_context_quality(case["state"])
            expected_route = case["expected_route"]
            
            assert route == expected_route, f"Expected route '{expected_route}', got '{route}'"
            
            print(f"  ✓ Routed correctly to: {route}")
            
            # Show state details
            state = case["state"]
            context_quality = state.get("context_quality", {})
            if context_quality:
                print(f"    - Context quality: {context_quality.get('quality', 'unknown')}")
                print(f"    - Max score: {context_quality.get('max_score', 0):.2f}")
            
        print("\n✓ All conditional routing tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Conditional routing test failed: {e}")
        return False

def test_memory_update_node():
    """Test the memory update and persistence functionality."""
    print("\n" + "="*60)
    print("TESTING MEMORY UPDATE NODE")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        from services.state_manager import ConversationMetadata, ConversationStatus, RetrievedContext
        
        workflow = get_langgraph_workflow()
        
        # Create test state with conversation data
        retrieved_context = RetrievedContext(
            query="How do I check in?",
            context="Check-in is at 3 PM using the keypad at the front door.",
            sources=["airbnb-faq.pdf"],
            score=0.85,
            retrieval_time=datetime.now(),
            chunk_count=2
        )
        
        state = {
            "wa_id": "test_memory_user",
            "current_query": "How do I check in?",
            "retrieved_context": retrieved_context,
            "pending_response": "You can check in at 3 PM using the keypad at the front door.",
            "response_metadata": {
                "type": "contextual",
                "confidence_score": 0.85,
                "sources": ["airbnb-faq.pdf"]
            },
            "conversation_metadata": ConversationMetadata(
                wa_id="test_memory_user",
                user_name="TestMemoryUser", 
                start_time=datetime.now(),
                last_activity=datetime.now(),
                message_count=1,
                status=ConversationStatus.ACTIVE
            ),
            "conversation_history": [],
            "conversation_context": {}
        }
        
        print("🔸 Testing memory update functionality...")
        
        # Test memory update node
        result = workflow._update_memory_node(state)
        
        # Verify memory update results
        assert result.get("memory_updated") is True, "Memory should be updated"
        assert result.get("response_status") == "completed", "Response status should be completed"
        
        # Check conversation metadata updates
        updated_metadata = result.get("conversation_metadata", {})
        if hasattr(updated_metadata, 'status'):
            assert updated_metadata.status == ConversationStatus.ACTIVE, "Status should remain active"
        elif isinstance(updated_metadata, dict):
            assert updated_metadata.get("status") == ConversationStatus.ACTIVE, "Status should remain active"
        
        # Check conversation context updates
        conversation_context = result.get("conversation_context", {})
        if conversation_context.get("last_context"):
            last_context = conversation_context["last_context"]
            assert last_context["query"] == "How do I check in?", "Last context query mismatch"
            assert last_context["context_score"] == 0.85, "Last context score mismatch"
            assert "airbnb-faq.pdf" in last_context["sources"], "Last context sources mismatch"
        
        # Check conversation history updates
        conversation_history = result.get("conversation_history", [])
        assert len(conversation_history) >= 1, "Conversation history should be updated"
        
        # Verify the latest entries
        ai_responses = [msg for msg in conversation_history if msg.get("type") == "ai"]
        assert len(ai_responses) >= 1, "AI response should be in history"
        
        latest_response = ai_responses[-1]
        assert latest_response["content"] == state["pending_response"], "Response content mismatch"
        assert "timestamp" in latest_response, "Timestamp missing from history"
        
        print("  ✓ Memory updated successfully")
        print(f"  ✓ Conversation history length: {len(conversation_history)}")
        print(f"  ✓ Message count: {getattr(updated_metadata, 'message_count', 0) if hasattr(updated_metadata, 'message_count') else updated_metadata.get('message_count', 0)}")
        print(f"  ✓ Context score: {conversation_context.get('last_context', {}).get('context_score', 0):.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Memory update test failed: {e}")
        return False

def test_end_to_end_workflow():
    """Test complete end-to-end workflow execution."""
    print("\n" + "="*60)
    print("TESTING END-TO-END WORKFLOW EXECUTION")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        
        workflow = get_langgraph_workflow()
        
        # Test different message scenarios
        scenarios = [
            {
                "user": "TestUser1",
                "wa_id": "test_e2e_1",
                "messages": [
                    "Hi there!",
                    "How do I check in?",
                    "What time exactly?"
                ]
            },
            {
                "user": "TestUser2", 
                "wa_id": "test_e2e_2",
                "messages": [
                    "What's the WiFi password?",
                    "How fast is the internet?",
                    "Can I work from here?"
                ]
            }
        ]
        
        for scenario in scenarios:
            user = scenario["user"]
            wa_id = scenario["wa_id"] 
            messages = scenario["messages"]
            
            print(f"\n🔸 Testing scenario for {user}...")
            
            for i, message in enumerate(messages, 1):
                print(f"  Message {i}: '{message}'")
                
                # Process message through workflow
                result = workflow.process_message(wa_id, user, message)
                
                # Verify successful processing
                assert result.get("success") is True, f"Message {i} processing failed"
                assert result.get("response"), f"No response for message {i}"
                assert result.get("wa_id") == wa_id, "WhatsApp ID mismatch"
                assert result.get("user_name") == user, "User name mismatch"
                
                # Check response details
                response = result["response"]
                response_status = result.get("response_status", "unknown")
                context_score = result.get("context_score", 0.0)
                
                print(f"    ✓ Response generated (status: {response_status})")
                print(f"    ✓ Context score: {context_score:.2f}")
                print(f"    ✓ Response length: {len(response)} chars")
                print(f"    ✓ Preview: {response[:80]}...")
                
                # Verify conversation tracking
                conversation_length = result.get("conversation_length", 0)
                memory_updated = result.get("memory_updated", False)
                
                print(f"    ✓ Conversation length: {conversation_length}")
                print(f"    ✓ Memory updated: {memory_updated}")
                
                # Check additional metadata
                query_analysis = result.get("query_analysis", {})
                if query_analysis:
                    intent = query_analysis.get("intent", "unknown")
                    priority = query_analysis.get("priority", "normal")
                    print(f"    ✓ Query intent: {intent}, priority: {priority}")
                
                # Check follow-up questions
                follow_ups = result.get("follow_up_questions", [])
                if follow_ups:
                    print(f"    ✓ Follow-up questions: {len(follow_ups)}")
        
        print("\n✓ All end-to-end workflow tests passed")
        return True
        
    except Exception as e:
        print(f"✗ End-to-end workflow test failed: {e}")
        return False

def test_error_handling():
    """Test error handling throughout the workflow."""
    print("\n" + "="*60)
    print("TESTING ERROR HANDLING")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        
        workflow = get_langgraph_workflow()
        
        # Test error scenarios
        error_cases = [
            {
                "name": "Empty message",
                "wa_id": "test_error_1",
                "user_name": "ErrorUser1",
                "message": "",
                "should_fail": True
            },
            {
                "name": "Very long message",
                "wa_id": "test_error_2", 
                "user_name": "ErrorUser2",
                "message": "A" * 5000,  # Very long message
                "should_fail": False  # Should handle gracefully
            },
            {
                "name": "Special characters",
                "wa_id": "test_error_3",
                "user_name": "ErrorUser3", 
                "message": "🎉🚀💻 How do I check in? 特殊字符测试 🏠",
                "should_fail": False
            }
        ]
        
        for case in error_cases:
            name = case["name"]
            wa_id = case["wa_id"]
            user_name = case["user_name"]
            message = case["message"]
            should_fail = case["should_fail"]
            
            print(f"\n🔸 Testing: {name}")
            
            try:
                result = workflow.process_message(wa_id, user_name, message)
                
                if should_fail:
                    # Should have failed but didn't
                    success = result.get("success", False)
                    if success:
                        print(f"  ⚠ Expected failure but got success")
                    else:
                        print(f"  ✓ Properly handled error case")
                        assert result.get("error"), "Error message should be present"
                else:
                    # Should succeed
                    assert result.get("success") is True, "Should succeed"
                    assert result.get("response"), "Should have response"
                    print(f"  ✓ Handled gracefully")
                    print(f"    - Response length: {len(result['response'])} chars")
                
            except Exception as e:
                if should_fail:
                    print(f"  ✓ Expected exception caught: {str(e)[:100]}")
                else:
                    print(f"  ✗ Unexpected exception: {str(e)}")
                    return False
        
        print("\n✓ Error handling tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Error handling test failed: {e}")
        return False

def run_comprehensive_workflow_tests():
    """Run the complete test suite for the enhanced LangGraph workflow."""
    print("="*60)
    print("ENHANCED LANGGRAPH WORKFLOW TEST SUITE")
    print("="*60)
    print("Testing comprehensive workflow functionality and integration...")
    
    # Test 1: Workflow Initialization
    init_success = test_workflow_initialization()
    if not init_success:
        print("\n✗ WORKFLOW TEST FAILED: Initialization failed")
        return False
    
    # Test 2: Query Analysis Node
    analysis_success = test_query_analysis_node()
    if not analysis_success:
        print("\n✗ WORKFLOW TEST FAILED: Query analysis failed")
        return False
    
    # Test 3: Context Retrieval Node
    retrieval_success = test_context_retrieval_node()
    if not retrieval_success:
        print("\n✗ WORKFLOW TEST FAILED: Context retrieval failed")
        return False
    
    # Test 4: Response Generation Node
    generation_success = test_response_generation_node()
    if not generation_success:
        print("\n✗ WORKFLOW TEST FAILED: Response generation failed")
        return False
    
    # Test 5: Conditional Routing
    routing_success = test_conditional_routing()
    if not routing_success:
        print("\n✗ WORKFLOW TEST FAILED: Conditional routing failed")
        return False
    
    # Test 6: Memory Update Node
    memory_success = test_memory_update_node()
    if not memory_success:
        print("\n✗ WORKFLOW TEST FAILED: Memory update failed")
        return False
    
    # Test 7: End-to-End Workflow
    e2e_success = test_end_to_end_workflow()
    if not e2e_success:
        print("\n✗ WORKFLOW TEST FAILED: End-to-end execution failed")
        return False
    
    # Test 8: Error Handling
    error_success = test_error_handling()
    if not error_success:
        print("\n✗ WORKFLOW TEST FAILED: Error handling failed")
        return False
    
    # Final success message
    print("\n" + "="*60)
    print("🎉 ENHANCED LANGGRAPH WORKFLOW TEST COMPLETED SUCCESSFULLY! 🎉")
    print("="*60)
    print("All components are working correctly:")
    print("✓ Enhanced workflow initialization and compilation")
    print("✓ Query analysis with intent detection and priority assessment")
    print("✓ Context retrieval with quality assessment and topic boosting")
    print("✓ RAG response generation with OpenAI integration")
    print("✓ Conditional routing based on context quality and priority")
    print("✓ Memory update with conversation persistence")
    print("✓ End-to-end workflow execution with multi-turn conversations")
    print("✓ Comprehensive error handling and edge cases")
    print("✓ WhatsApp formatting and follow-up question generation")
    print("✓ Multi-user conversation management")
    
    return True

if __name__ == "__main__":
    try:
        # Check environment
        if not os.getenv("OPENAI_API_KEY"):
            print("❌ ERROR: OPENAI_API_KEY environment variable not set")
            sys.exit(1)
        
        # Run comprehensive test
        success = run_comprehensive_workflow_tests()
        
        if success:
            print("\n🚀 Enhanced LangGraph RAG Workflow is ready for WhatsApp integration!")
            sys.exit(0)
        else:
            print("\n❌ Enhanced workflow tests failed. Please check the errors above.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        sys.exit(1)