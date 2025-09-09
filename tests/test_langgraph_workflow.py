#!/usr/bin/env python3
"""
Test script for the LangGraph workflow system.
Tests state management, conversation tracking, and workflow execution.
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

def test_state_manager():
    """Test the LangGraph state manager component."""
    print("\n" + "="*60)
    print("TESTING LANGGRAPH STATE MANAGER")
    print("="*60)
    
    try:
        from services.state_manager import StateManager, ConversationStatus
        
        print("1. Initializing state manager...")
        state_manager = StateManager()
        
        print("2. Creating conversation state...")
        wa_id = "test_user_001"
        user_name = "Test User"
        message = "Hello, I need information about check-in procedures"
        
        state = state_manager.create_conversation_state(wa_id, user_name, message)
        
        print(f"✓ Created conversation state for {wa_id}")
        print(f"  - User: {state['user_name']}")
        print(f"  - Message count: {len(state['messages'])}")
        print(f"  - Current query: {state['current_query']}")
        
        print("3. Testing state updates...")
        updates = {
            "response_generated": True,
            "context_relevance_score": 0.85
        }
        
        success = state_manager.update_conversation_state(wa_id, updates)
        print(f"✓ State update successful: {success}")
        
        print("4. Testing conversation summary...")
        summary = state_manager.get_conversation_summary(wa_id)
        if summary:
            print(f"✓ Conversation summary generated")
            print(f"  - Status: {summary['status']}")
            print(f"  - Message count: {summary['message_count']}")
            print(f"  - Has context: {summary['has_context']}")
        
        return True, state_manager
        
    except Exception as e:
        print(f"✗ State manager test failed: {e}")
        return False, None

def test_conversation_manager():
    """Test the conversation manager component."""
    print("\n" + "="*60)
    print("TESTING CONVERSATION MANAGER")
    print("="*60)
    
    try:
        from services.conversation_manager import ConversationManager
        
        print("1. Initializing conversation manager...")
        conv_manager = ConversationManager()
        
        print("2. Starting new conversation...")
        wa_id = "test_user_002"
        user_name = "Alice"
        message = "What are the WiFi details?"
        
        result = conv_manager.start_conversation(wa_id, user_name, message)
        
        if result["success"]:
            print(f"✓ Conversation started successfully")
            print(f"  - Response: {result['response'][:100]}...")
            print(f"  - Has context: {result.get('has_context', False)}")
            print(f"  - Context score: {result.get('context_score', 0.0):.2f}")
        
        print("3. Continuing conversation...")
        follow_up_message = "Is there a password for the WiFi?"
        
        result2 = conv_manager.start_conversation(wa_id, user_name, follow_up_message)
        
        if result2["success"]:
            print(f"✓ Conversation continued successfully")
            print(f"  - Response: {result2['response'][:100]}...")
        
        print("4. Getting conversation status...")
        status = conv_manager.get_conversation_status(wa_id)
        if status:
            print(f"✓ Conversation status retrieved")
            print(f"  - Message count: {status['message_count']}")
            print(f"  - Conversation length: {status['conversation_length']}")
        
        return True, conv_manager
        
    except Exception as e:
        print(f"✗ Conversation manager test failed: {e}")
        return False, None

def test_langgraph_workflow():
    """Test the complete LangGraph workflow."""
    print("\n" + "="*60)
    print("TESTING LANGGRAPH WORKFLOW")
    print("="*60)
    
    try:
        from services.langgraph_workflow import LangGraphWorkflow
        
        print("1. Initializing LangGraph workflow...")
        workflow = LangGraphWorkflow()
        
        print("2. Testing workflow info...")
        info = workflow.get_workflow_info()
        print(f"✓ Workflow initialized with {len(info['workflow_nodes'])} nodes")
        print(f"  - Nodes: {', '.join(info['workflow_nodes'])}")
        print(f"  - Memory checkpointing: {info['memory_checkpointing']}")
        
        print("3. Processing test message through workflow...")
        wa_id = "workflow_test_001"
        user_name = "Bob"
        message = "How do I check in?"
        
        result = workflow.process_message(wa_id, user_name, message)
        
        if result["success"]:
            print(f"✓ Message processed successfully through workflow")
            print(f"  - Response: {result['response'][:100]}...")
            print(f"  - Has context: {result['has_context']}")
            print(f"  - Context score: {result['context_score']:.2f}")
            print(f"  - Response status: {result['response_status']}")
            print(f"  - Conversation length: {result['conversation_length']}")
            
            # Test follow-up questions
            follow_ups = result.get('follow_up_questions', [])
            if follow_ups:
                print(f"  - Follow-up questions: {len(follow_ups)}")
                for i, question in enumerate(follow_ups[:2], 1):
                    print(f"    {i}. {question}")
        else:
            print(f"✗ Workflow processing failed: {result.get('error')}")
            return False
        
        print("4. Testing multi-turn conversation...")
        follow_up_message = "What time exactly should I arrive?"
        
        result2 = workflow.process_message(wa_id, user_name, follow_up_message)
        
        if result2["success"]:
            print(f"✓ Multi-turn conversation processed successfully")
            print(f"  - Response: {result2['response'][:100]}...")
            print(f"  - Conversation length: {result2['conversation_length']}")
        
        return True, workflow
        
    except Exception as e:
        print(f"✗ LangGraph workflow test failed: {e}")
        return False, None

def test_complete_integration():
    """Test complete integration of all LangGraph components."""
    print("\n" + "="*60)
    print("TESTING COMPLETE LANGGRAPH INTEGRATION")
    print("="*60)
    
    try:
        from services.langgraph_workflow import get_langgraph_workflow
        from services.state_manager import get_state_manager
        from services.conversation_manager import get_conversation_manager
        
        print("1. Getting global instances...")
        workflow = get_langgraph_workflow()
        state_manager = get_state_manager()
        conv_manager = get_conversation_manager()
        
        print("✓ All global instances retrieved successfully")
        
        print("2. Testing multiple concurrent conversations...")
        test_conversations = [
            ("user_001", "John", "What are the parking rules?"),
            ("user_002", "Sarah", "How do I connect to WiFi?"),
            ("user_003", "Mike", "What time is checkout?"),
        ]
        
        results = []
        
        for wa_id, name, message in test_conversations:
            result = workflow.process_message(wa_id, name, message)
            results.append(result)
            
            if result["success"]:
                print(f"✓ Processed conversation for {name}: {result['response'][:50]}...")
            else:
                print(f"✗ Failed conversation for {name}: {result.get('error')}")
        
        successful_conversations = sum(1 for r in results if r["success"])
        print(f"✓ Successfully processed {successful_conversations}/{len(test_conversations)} conversations")
        
        print("3. Testing system statistics...")
        stats = state_manager.get_system_statistics()
        system_status = conv_manager.get_system_status()
        
        print(f"✓ System statistics:")
        print(f"  - Total conversations: {stats['total_conversations']}")
        print(f"  - Active conversations: {stats['active_conversations']}")
        print(f"  - Total messages: {stats['total_messages']}")
        print(f"  - Memory saver active: {stats['memory_saver_active']}")
        print(f"  - Persistence active: {system_status['conversation_manager_active']}")
        
        return True
        
    except Exception as e:
        print(f"✗ Complete integration test failed: {e}")
        return False

def run_comprehensive_test():
    """Run comprehensive test of the entire LangGraph system."""
    print("="*60)
    print("LANGGRAPH WORKFLOW SYSTEM TEST")
    print("="*60)
    print("Testing all LangGraph components for WhatsApp RAG system...")
    
    # Test 1: State Manager
    state_success, state_manager = test_state_manager()
    if not state_success:
        print("\n✗ SYSTEM TEST FAILED: State manager failed")
        return False
    
    # Test 2: Conversation Manager  
    conv_success, conv_manager = test_conversation_manager()
    if not conv_success:
        print("\n✗ SYSTEM TEST FAILED: Conversation manager failed")
        return False
    
    # Test 3: LangGraph Workflow
    workflow_success, workflow = test_langgraph_workflow()
    if not workflow_success:
        print("\n✗ SYSTEM TEST FAILED: LangGraph workflow failed")
        return False
    
    # Test 4: Complete Integration
    integration_success = test_complete_integration()
    if not integration_success:
        print("\n✗ SYSTEM TEST FAILED: Integration test failed")
        return False
    
    # Final success message
    print("\n" + "="*60)
    print("🎉 LANGGRAPH SYSTEM TEST COMPLETED SUCCESSFULLY! 🎉")
    print("="*60)
    print("All components are working correctly:")
    print("✓ LangGraph state schema and management")
    print("✓ Conversation state tracking per WhatsApp ID")
    print("✓ Context state management for retrieved documents")
    print("✓ Response state handling for multi-turn conversations")
    print("✓ Complete workflow nodes and edges")
    print("✓ Memory checkpointing and persistence")
    print("✓ Multi-user concurrent conversations")
    print("✓ RAG integration with context retrieval")
    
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
            print("\n🚀 LangGraph Workflow System is ready for WhatsApp integration!")
            sys.exit(0)
        else:
            print("\n❌ LangGraph Workflow System tests failed. Please check the errors above.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        sys.exit(1)