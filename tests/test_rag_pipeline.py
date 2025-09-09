#!/usr/bin/env python3
"""
Test script for the RAG document processing pipeline.
Tests PDF processing, vector storage, and semantic retrieval.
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

def test_document_processor():
    """Test the document processor component."""
    print("\n" + "="*60)
    print("TESTING DOCUMENT PROCESSOR")
    print("="*60)
    
    try:
        from services.document_processor import DocumentProcessor, process_airbnb_faq
        
        # Test PDF processing
        print("1. Testing PDF processing...")
        chunks = process_airbnb_faq()
        
        print(f"✓ Successfully processed PDF into {len(chunks)} chunks")
        
        # Display sample chunk
        if chunks:
            sample = chunks[0]
            print(f"✓ Sample chunk preview:")
            print(f"  - ID: {sample.get('chunk_id')}")
            print(f"  - Size: {sample.get('chunk_size')} characters")
            print(f"  - Source: {sample.get('source')}")
            print(f"  - Has embedding: {'embedding' in sample}")
            print(f"  - Text preview: {sample['text'][:150]}...")
        
        return True, chunks
        
    except Exception as e:
        print(f"✗ Document processor test failed: {e}")
        return False, None

def test_vector_store(chunks):
    """Test the vector store component."""
    print("\n" + "="*60)
    print("TESTING VECTOR STORE")
    print("="*60)
    
    try:
        from services.vector_store import VectorStore
        
        print("1. Initializing vector store...")
        vector_store = VectorStore(collection_name="test_airbnb_faq")
        
        # Clear any existing data
        vector_store.clear_collection()
        
        print("2. Adding documents to vector store...")
        success = vector_store.add_documents(chunks)
        
        if success:
            print(f"✓ Successfully added {len(chunks)} documents to vector store")
        else:
            raise Exception("Failed to add documents")
        
        print("3. Testing collection info...")
        info = vector_store.get_collection_info()
        print(f"✓ Collection contains {info['document_count']} documents")
        
        print("4. Testing similarity search...")
        from langchain_openai import OpenAIEmbeddings
        from dotenv import load_dotenv
        
        load_dotenv()
        embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
        
        test_query = "What are the check-in procedures?"
        query_embedding = embeddings.embed_query(test_query)
        
        results = vector_store.similarity_search(
            query_embedding=query_embedding,
            n_results=3,
            score_threshold=0.5
        )
        
        print(f"✓ Similarity search returned {len(results)} results")
        if results:
            print(f"  - Best match score: {results[0]['score']:.3f}")
            print(f"  - Best match preview: {results[0]['text'][:100]}...")
        
        return True, vector_store
        
    except Exception as e:
        print(f"✗ Vector store test failed: {e}")
        return False, None

def test_rag_service():
    """Test the RAG document service."""
    print("\n" + "="*60)
    print("TESTING RAG SERVICE")
    print("="*60)
    
    try:
        from services.rag_document_service import get_rag_service
        
        print("1. Initializing RAG service...")
        rag_service = get_rag_service(force_rebuild=True)
        
        print("2. Checking system status...")
        status = rag_service.check_system_status()
        
        if status["system_ready"]:
            print("✓ RAG system is ready")
            print(f"  - Documents: {status['vector_store_info']['document_count']}")
            print(f"  - Embedding model: {status['embedding_model']}")
        else:
            raise Exception(f"RAG system not ready: {status.get('error', 'Unknown error')}")
        
        print("3. Testing context retrieval...")
        test_queries = [
            "How do I check in?",
            "What are the WiFi details?",
            "Where can I park?",
            "What time is checkout?",
            "Are pets allowed?"
        ]
        
        for query in test_queries:
            context = rag_service.get_context_string(query, n_results=2)
            
            if "No relevant context" not in context:
                print(f"✓ Query: '{query}' - Found relevant context ({len(context)} chars)")
            else:
                print(f"⚠ Query: '{query}' - No relevant context found")
        
        return True, rag_service
        
    except Exception as e:
        print(f"✗ RAG service test failed: {e}")
        return False, None

def test_semantic_retriever():
    """Test the semantic retriever."""
    print("\n" + "="*60)
    print("TESTING SEMANTIC RETRIEVER")
    print("="*60)
    
    try:
        from services.retriever import get_semantic_retriever, quick_retrieve
        
        print("1. Initializing semantic retriever...")
        retriever = get_semantic_retriever()
        
        print("2. Testing retrieval methods...")
        test_query = "What are the house rules?"
        
        # Test basic retrieval
        results = retriever.retrieve(test_query)
        print(f"✓ Basic retrieval: {len(results)} results")
        
        if results:
            print(f"  - Best match score: {results[0].score:.3f}")
            print(f"  - Source: {results[0].source}")
        
        # Test context window retrieval
        used_results, context = retriever.retrieve_with_context_window(test_query)
        print(f"✓ Context window: {len(used_results)} chunks, {len(context)} chars")
        
        # Test best match
        best_match = retriever.retrieve_best_match(test_query)
        if best_match:
            print(f"✓ Best match: score {best_match.score:.3f}")
        
        # Test quality assessment
        quality = retriever.check_retrieval_quality(test_query)
        print(f"✓ Retrieval quality: {quality['quality']} (max score: {quality.get('max_score', 0):.3f})")
        
        # Test quick retrieve function
        quick_context = quick_retrieve(test_query)
        print(f"✓ Quick retrieve: {len(quick_context)} chars")
        
        return True
        
    except Exception as e:
        print(f"✗ Semantic retriever test failed: {e}")
        return False

def run_comprehensive_test():
    """Run comprehensive test of the entire RAG pipeline."""
    print("="*60)
    print("RAG DOCUMENT PROCESSING PIPELINE TEST")
    print("="*60)
    print("Testing all components of the RAG system...")
    
    # Test 1: Document Processor
    processor_success, chunks = test_document_processor()
    if not processor_success:
        print("\n✗ PIPELINE TEST FAILED: Document processor failed")
        return False
    
    # Test 2: Vector Store
    vector_success, vector_store = test_vector_store(chunks)
    if not vector_success:
        print("\n✗ PIPELINE TEST FAILED: Vector store failed")
        return False
    
    # Test 3: RAG Service
    rag_success, rag_service = test_rag_service()
    if not rag_success:
        print("\n✗ PIPELINE TEST FAILED: RAG service failed")
        return False
    
    # Test 4: Semantic Retriever
    retriever_success = test_semantic_retriever()
    if not retriever_success:
        print("\n✗ PIPELINE TEST FAILED: Semantic retriever failed")
        return False
    
    # Final integration test
    print("\n" + "="*60)
    print("FINAL INTEGRATION TEST")
    print("="*60)
    
    try:
        from services.retriever import quick_retrieve
        
        integration_queries = [
            "How do I get the WiFi password?",
            "What time should I check out?",
            "Can I bring my dog?",
            "Where is the nearest metro station?",
            "How do I use the air conditioning?"
        ]
        
        print("Testing end-to-end query processing...")
        
        for i, query in enumerate(integration_queries, 1):
            context = quick_retrieve(query, n_results=2)
            
            if context and "No relevant context" not in context:
                print(f"✓ Integration test {i}: '{query}' - SUCCESS")
            else:
                print(f"⚠ Integration test {i}: '{query}' - No context found")
        
        print("\n" + "="*60)
        print("🎉 PIPELINE TEST COMPLETED SUCCESSFULLY! 🎉")
        print("="*60)
        print("All components are working correctly:")
        print("✓ PDF processing and chunking")
        print("✓ Embedding generation")
        print("✓ Vector storage and retrieval")
        print("✓ Semantic search")
        print("✓ RAG service integration")
        print("✓ End-to-end query processing")
        
        return True
        
    except Exception as e:
        print(f"\n✗ INTEGRATION TEST FAILED: {e}")
        return False

if __name__ == "__main__":
    try:
        # Check environment
        if not os.getenv("OPENAI_API_KEY"):
            print("❌ ERROR: OPENAI_API_KEY environment variable not set")
            sys.exit(1)
        
        # Run comprehensive test
        success = run_comprehensive_test()
        
        if success:
            print("\n🚀 RAG Pipeline is ready for integration with WhatsApp bot!")
            sys.exit(0)
        else:
            print("\n❌ RAG Pipeline tests failed. Please check the errors above.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        sys.exit(1)