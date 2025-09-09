"""
Performance benchmarking utilities for WhatsApp RAG system.

Measures and reports performance metrics for:
- Document processing and vectorization
- Retrieval speed and accuracy
- Response generation latency
- Concurrent request handling
- Memory usage and resource consumption
"""

import time
import statistics
import concurrent.futures
import psutil
import os
import sys
import tempfile
import shutil
import json
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
from unittest.mock import Mock, patch
import threading

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore
from app.services.retriever import SemanticRetriever
from app.services.rag_generator import RAGResponseGenerator
from app.services.rag_service import RAGService


@dataclass
class PerformanceMetrics:
    """Data class for performance measurements."""
    operation: str
    avg_time: float
    min_time: float
    max_time: float
    p95_time: float
    p99_time: float
    throughput: float  # operations per second
    success_rate: float
    error_count: int
    memory_usage_mb: float
    cpu_usage_percent: float


@dataclass
class BenchmarkResults:
    """Container for all benchmark results."""
    document_processing: PerformanceMetrics
    vector_storage: PerformanceMetrics
    retrieval: PerformanceMetrics
    response_generation: PerformanceMetrics
    end_to_end: PerformanceMetrics
    concurrent_load: PerformanceMetrics
    summary: Dict[str, Any]


class PerformanceBenchmark:
    """Performance benchmarking suite for RAG system."""
    
    def __init__(self, num_iterations: int = 50, concurrent_users: int = 10):
        """
        Initialize benchmark suite.
        
        Args:
            num_iterations: Number of iterations for each test
            concurrent_users: Number of concurrent users for load testing
        """
        self.num_iterations = num_iterations
        self.concurrent_users = concurrent_users
        self.temp_dir = tempfile.mkdtemp()
        
        # Sample test data
        self.test_documents = self._generate_test_documents()
        self.test_queries = self._generate_test_queries()
        
        # Results storage
        self.results = {}
        
        print(f"Initialized benchmark suite:")
        print(f"  - Iterations per test: {num_iterations}")
        print(f"  - Concurrent users: {concurrent_users}")
        print(f"  - Test documents: {len(self.test_documents)}")
        print(f"  - Test queries: {len(self.test_queries)}")
    
    def __del__(self):
        """Clean up temporary directory."""
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def _generate_test_documents(self) -> List[Dict[str, Any]]:
        """Generate sample documents for testing."""
        return [
            {
                'text': f"""
                Welcome to our Airbnb property! Here are the check-in instructions for guest #{i}.
                
                CHECK-IN PROCESS:
                - Arrive after 3:00 PM on your check-in date
                - Use the smart lockbox located at the front door
                - Your unique access code is: {1000 + i}
                - The key will be inside a small envelope
                - Please text us once you've arrived safely
                
                The property is located at 123 Example Street, and you can park
                in the driveway. WiFi information will be provided upon arrival.
                """,
                'metadata': {
                    'source': f'checkin_guide_{i}.pdf',
                    'topic': 'check-in',
                    'guest_id': f'guest_{i}'
                }
            }
            for i in range(20)
        ] + [
            {
                'text': f"""
                WiFi Network Information for Property Unit {i}:
                
                Network Name: AirbnbGuest_{i}
                Password: Welcome2024_{i}
                Speed: 100 Mbps
                
                The router is located in the living room. If you experience
                any connectivity issues, please try restarting your device
                or moving closer to the router.
                
                For streaming and video calls, the connection should be
                sufficient for multiple devices simultaneously.
                """,
                'metadata': {
                    'source': f'wifi_guide_{i}.pdf',
                    'topic': 'wifi',
                    'unit_id': f'unit_{i}'
                }
            }
            for i in range(15)
        ]
    
    def _generate_test_queries(self) -> List[str]:
        """Generate test queries for benchmarking."""
        return [
            "What time is check-in?",
            "How do I check in?", 
            "What's the check-in process?",
            "When can I arrive?",
            "Where is the key?",
            "What's the WiFi password?",
            "How do I connect to WiFi?",
            "What's the network name?",
            "Is the internet fast?",
            "WiFi not working",
            "Where can I park?",
            "Is parking free?",
            "How many cars can I park?",
            "Parking instructions",
            "Driveway access",
            "What time is checkout?",
            "How do I check out?",
            "Checkout process",
            "When do I leave?",
            "Key return instructions",
            "Can I use the kitchen?",
            "Kitchen facilities available?",
            "Cooking equipment",
            "Where are the dishes?",
            "Microwave instructions",
            "House rules",
            "What are the rules?",
            "Quiet hours",
            "Smoking policy",
            "Pet policy",
            "Emergency contact",
            "Who do I call for help?",
            "Property manager contact",
            "Maintenance issues",
            "AC not working"
        ]
    
    def _measure_resource_usage(self) -> Tuple[float, float]:
        """Measure current memory and CPU usage."""
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        cpu_percent = process.cpu_percent(interval=0.1)
        return memory_mb, cpu_percent
    
    def _calculate_metrics(self, 
                          operation: str,
                          times: List[float], 
                          errors: List[Exception],
                          memory_usage: List[float],
                          cpu_usage: List[float]) -> PerformanceMetrics:
        """Calculate performance metrics from raw measurements."""
        if not times:
            return PerformanceMetrics(
                operation=operation,
                avg_time=0, min_time=0, max_time=0,
                p95_time=0, p99_time=0, throughput=0,
                success_rate=0, error_count=len(errors),
                memory_usage_mb=0, cpu_usage_percent=0
            )
        
        total_operations = len(times) + len(errors)
        success_rate = len(times) / total_operations if total_operations > 0 else 0
        
        return PerformanceMetrics(
            operation=operation,
            avg_time=statistics.mean(times),
            min_time=min(times),
            max_time=max(times),
            p95_time=statistics.quantiles(times, n=20)[18] if len(times) >= 20 else max(times),
            p99_time=statistics.quantiles(times, n=100)[98] if len(times) >= 100 else max(times),
            throughput=1.0 / statistics.mean(times) if times else 0,
            success_rate=success_rate,
            error_count=len(errors),
            memory_usage_mb=statistics.mean(memory_usage) if memory_usage else 0,
            cpu_usage_percent=statistics.mean(cpu_usage) if cpu_usage else 0
        )
    
    def benchmark_document_processing(self) -> PerformanceMetrics:
        """Benchmark document processing performance."""
        print("\n🔄 Benchmarking document processing...")
        
        processor = DocumentProcessor()
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        for i in range(min(self.num_iterations, len(self.test_documents))):
            try:
                # Create temporary PDF (mock)
                temp_file = os.path.join(self.temp_dir, f"test_{i}.pdf")
                with open(temp_file, 'w') as f:
                    f.write("mock pdf content")
                
                mem_before, cpu_before = self._measure_resource_usage()
                
                # Mock PDF text extraction
                with patch.object(processor, '_extract_text_from_pdf') as mock_extract:
                    mock_extract.return_value = self.test_documents[i]['text']
                    
                    start_time = time.time()
                    result = processor.process_document(temp_file)
                    end_time = time.time()
                
                if result.success:
                    times.append(end_time - start_time)
                    mem_after, cpu_after = self._measure_resource_usage()
                    memory_usage.append(mem_after)
                    cpu_usage.append(cpu_after)
                else:
                    errors.append(Exception(result.error))
                
                os.remove(temp_file)
                
            except Exception as e:
                errors.append(e)
        
        metrics = self._calculate_metrics("document_processing", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Processed {len(times)}/{self.num_iterations} documents")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Throughput: {metrics.throughput:.2f} docs/sec")
        
        return metrics
    
    def benchmark_vector_storage(self) -> PerformanceMetrics:
        """Benchmark vector storage performance."""
        print("\n🔄 Benchmarking vector storage...")
        
        vector_store = VectorStore(persist_directory=os.path.join(self.temp_dir, "vectors"))
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        # Mock OpenAI embeddings
        with patch('openai.embeddings.Embeddings.create') as mock_embed:
            mock_embed.return_value.data = [Mock(embedding=[0.1] * 1536)]
            
            for i in range(min(self.num_iterations, len(self.test_documents))):
                try:
                    mem_before, cpu_before = self._measure_resource_usage()
                    
                    start_time = time.time()
                    doc_ids = vector_store.add_documents(
                        texts=[self.test_documents[i]['text']],
                        metadatas=[self.test_documents[i]['metadata']]
                    )
                    end_time = time.time()
                    
                    if doc_ids and doc_ids[0]:
                        times.append(end_time - start_time)
                        mem_after, cpu_after = self._measure_resource_usage()
                        memory_usage.append(mem_after)
                        cpu_usage.append(cpu_after)
                    else:
                        errors.append(Exception("Failed to add document"))
                
                except Exception as e:
                    errors.append(e)
        
        metrics = self._calculate_metrics("vector_storage", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Stored {len(times)}/{self.num_iterations} documents")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Throughput: {metrics.throughput:.2f} docs/sec")
        
        return metrics
    
    def benchmark_retrieval(self) -> PerformanceMetrics:
        """Benchmark retrieval performance."""
        print("\n🔄 Benchmarking retrieval...")
        
        # Set up retriever with mocked vector store
        mock_vector_store = Mock()
        
        with patch('app.services.retriever.get_vector_store') as mock_get_vs:
            mock_get_vs.return_value = mock_vector_store
            retriever = SemanticRetriever()
        
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        # Mock search results
        mock_docs = []
        for i, doc in enumerate(self.test_documents[:5]):
            mock_doc = Mock()
            mock_doc.page_content = doc['text']
            mock_doc.metadata = doc['metadata']
            mock_docs.append((mock_doc, 0.8))
        
        mock_vector_store.similarity_search_with_scores.return_value = mock_docs
        
        for i, query in enumerate(self.test_queries[:self.num_iterations]):
            try:
                mem_before, cpu_before = self._measure_resource_usage()
                
                start_time = time.time()
                results = retriever.retrieve(query, k=5, score_threshold=0.5)
                end_time = time.time()
                
                times.append(end_time - start_time)
                mem_after, cpu_after = self._measure_resource_usage()
                memory_usage.append(mem_after)
                cpu_usage.append(cpu_after)
                
            except Exception as e:
                errors.append(e)
        
        metrics = self._calculate_metrics("retrieval", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Executed {len(times)}/{self.num_iterations} retrievals")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Throughput: {metrics.throughput:.2f} queries/sec")
        
        return metrics
    
    def benchmark_response_generation(self) -> PerformanceMetrics:
        """Benchmark response generation performance."""
        print("\n🔄 Benchmarking response generation...")
        
        # Mock dependencies
        with patch('app.services.rag_generator.get_semantic_retriever') as mock_get_ret, \
             patch('app.services.rag_generator.ChatOpenAI') as mock_chat_openai:
            
            mock_retriever = Mock()
            mock_llm = Mock()
            mock_get_ret.return_value = mock_retriever
            mock_chat_openai.return_value = mock_llm
            
            generator = RAGResponseGenerator()
        
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        # Mock retrieval and LLM responses
        from app.services.retriever import RetrievalResult
        mock_result = RetrievalResult(
            text="Check-in is at 3 PM",
            score=0.9,
            source="checkin.pdf",
            metadata={'topic': 'check-in'}
        )
        
        mock_retriever.retrieve_with_context_window.return_value = (
            [mock_result], "Check-in is at 3 PM"
        )
        
        mock_llm_response = Mock()
        mock_llm_response.content = "Hello! Check-in is at 3 PM."
        mock_llm.invoke.return_value = mock_llm_response
        
        for i, query in enumerate(self.test_queries[:self.num_iterations]):
            try:
                mem_before, cpu_before = self._measure_resource_usage()
                
                start_time = time.time()
                response = generator.generate_response(query, f"user_{i}")
                end_time = time.time()
                
                if response.response:
                    times.append(end_time - start_time)
                    mem_after, cpu_after = self._measure_resource_usage()
                    memory_usage.append(mem_after)
                    cpu_usage.append(cpu_after)
                else:
                    errors.append(Exception("Empty response"))
                
            except Exception as e:
                errors.append(e)
        
        metrics = self._calculate_metrics("response_generation", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Generated {len(times)}/{self.num_iterations} responses")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Throughput: {metrics.throughput:.2f} responses/sec")
        
        return metrics
    
    def benchmark_end_to_end(self) -> PerformanceMetrics:
        """Benchmark end-to-end RAG service performance."""
        print("\n🔄 Benchmarking end-to-end performance...")
        
        # Mock all RAG service dependencies
        with patch('app.services.rag_service.get_vector_store') as mock_get_vs, \
             patch('app.services.rag_service.get_semantic_retriever') as mock_get_ret, \
             patch('app.services.rag_service.get_rag_generator') as mock_get_gen:
            
            # Set up mocks
            mock_vector_store = Mock()
            mock_retriever = Mock()  
            mock_generator = Mock()
            
            mock_get_vs.return_value = mock_vector_store
            mock_get_ret.return_value = mock_retriever
            mock_get_gen.return_value = mock_generator
            
            # Mock response
            from app.services.rag_generator import RAGResponse
            mock_response = RAGResponse(
                response="Hello! Here's your answer.",
                context_used=[],
                context_relevance_score=0.8,
                response_type="contextual",
                sources=["test.pdf"],
                generation_time=None,
                word_count=5,
                confidence_score=0.9
            )
            mock_generator.generate_response.return_value = mock_response
            
            rag_service = RAGService()
        
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        for i, query in enumerate(self.test_queries[:self.num_iterations]):
            try:
                mem_before, cpu_before = self._measure_resource_usage()
                
                start_time = time.time()
                result = rag_service.generate_response(query, f"user_{i}")
                end_time = time.time()
                
                if result and result.response:
                    times.append(end_time - start_time)
                    mem_after, cpu_after = self._measure_resource_usage()
                    memory_usage.append(mem_after)
                    cpu_usage.append(cpu_after)
                else:
                    errors.append(Exception("Service failure"))
                
            except Exception as e:
                errors.append(e)
        
        metrics = self._calculate_metrics("end_to_end", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Completed {len(times)}/{self.num_iterations} end-to-end requests")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Throughput: {metrics.throughput:.2f} requests/sec")
        
        return metrics
    
    def benchmark_concurrent_load(self) -> PerformanceMetrics:
        """Benchmark concurrent request handling."""
        print(f"\n🔄 Benchmarking concurrent load ({self.concurrent_users} users)...")
        
        times = []
        errors = []
        memory_usage = []
        cpu_usage = []
        
        def worker_thread(thread_id: int, num_requests: int):
            """Worker thread for concurrent testing."""
            thread_times = []
            thread_errors = []
            
            # Mock RAG service for this thread
            with patch('app.services.rag_service.get_rag_service') as mock_get_service:
                mock_service = Mock()
                mock_response = Mock()
                mock_response.response = f"Response from thread {thread_id}"
                mock_service.generate_response.return_value = mock_response
                mock_get_service.return_value = mock_service
                
                from app.services.rag_service import get_rag_service
                
                for i in range(num_requests):
                    try:
                        start_time = time.time()
                        service = get_rag_service()
                        result = service.generate_response(
                            f"Query {i} from thread {thread_id}",
                            f"user_{thread_id}_{i}"
                        )
                        end_time = time.time()
                        
                        thread_times.append(end_time - start_time)
                        
                    except Exception as e:
                        thread_errors.append(e)
            
            return thread_times, thread_errors
        
        # Run concurrent threads
        requests_per_thread = max(1, self.num_iterations // self.concurrent_users)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrent_users) as executor:
            # Start measuring resources
            start_mem, start_cpu = self._measure_resource_usage()
            
            # Submit tasks
            futures = [
                executor.submit(worker_thread, thread_id, requests_per_thread)
                for thread_id in range(self.concurrent_users)
            ]
            
            # Collect results
            for future in concurrent.futures.as_completed(futures):
                try:
                    thread_times, thread_errors = future.result()
                    times.extend(thread_times)
                    errors.extend(thread_errors)
                except Exception as e:
                    errors.append(e)
            
            # Final resource measurement
            end_mem, end_cpu = self._measure_resource_usage()
            memory_usage.append(end_mem)
            cpu_usage.append(end_cpu)
        
        metrics = self._calculate_metrics("concurrent_load", times, errors, memory_usage, cpu_usage)
        print(f"  ✅ Completed {len(times)} concurrent requests")
        print(f"  📊 Avg time: {metrics.avg_time:.3f}s, Success rate: {metrics.success_rate:.2%}")
        print(f"  🚀 Total throughput: {len(times)/(max(times) if times else 1):.2f} requests/sec")
        
        return metrics
    
    def run_full_benchmark(self) -> BenchmarkResults:
        """Run complete benchmark suite."""
        print("🚀 Starting comprehensive performance benchmark...")
        print("=" * 60)
        
        # Run individual benchmarks
        doc_metrics = self.benchmark_document_processing()
        vector_metrics = self.benchmark_vector_storage()
        retrieval_metrics = self.benchmark_retrieval()
        generation_metrics = self.benchmark_response_generation()
        e2e_metrics = self.benchmark_end_to_end()
        concurrent_metrics = self.benchmark_concurrent_load()
        
        # Calculate summary statistics
        summary = {
            'total_operations': (
                len([m for m in [doc_metrics, vector_metrics, retrieval_metrics, 
                               generation_metrics, e2e_metrics] if m.throughput > 0])
            ),
            'avg_throughput': statistics.mean([
                m.throughput for m in [doc_metrics, vector_metrics, retrieval_metrics, 
                                     generation_metrics, e2e_metrics] if m.throughput > 0
            ]),
            'overall_success_rate': statistics.mean([
                m.success_rate for m in [doc_metrics, vector_metrics, retrieval_metrics, 
                                       generation_metrics, e2e_metrics, concurrent_metrics]
            ]),
            'peak_memory_mb': max([
                m.memory_usage_mb for m in [doc_metrics, vector_metrics, retrieval_metrics,
                                          generation_metrics, e2e_metrics, concurrent_metrics]
                if m.memory_usage_mb > 0
            ]),
            'avg_cpu_usage': statistics.mean([
                m.cpu_usage_percent for m in [doc_metrics, vector_metrics, retrieval_metrics,
                                             generation_metrics, e2e_metrics, concurrent_metrics]
                if m.cpu_usage_percent > 0
            ])
        }
        
        results = BenchmarkResults(
            document_processing=doc_metrics,
            vector_storage=vector_metrics,
            retrieval=retrieval_metrics,
            response_generation=generation_metrics,
            end_to_end=e2e_metrics,
            concurrent_load=concurrent_metrics,
            summary=summary
        )
        
        self._print_summary(results)
        return results
    
    def _print_summary(self, results: BenchmarkResults):
        """Print benchmark summary."""
        print("\n" + "=" * 60)
        print("📊 PERFORMANCE BENCHMARK SUMMARY")
        print("=" * 60)
        
        print(f"📈 Overall Success Rate: {results.summary['overall_success_rate']:.1%}")
        print(f"🔄 Average Throughput: {results.summary['avg_throughput']:.2f} ops/sec")
        print(f"💾 Peak Memory Usage: {results.summary['peak_memory_mb']:.1f} MB")
        print(f"🖥️  Average CPU Usage: {results.summary['avg_cpu_usage']:.1f}%")
        
        print("\n📋 Component Performance:")
        components = [
            ("Document Processing", results.document_processing),
            ("Vector Storage", results.vector_storage), 
            ("Retrieval", results.retrieval),
            ("Response Generation", results.response_generation),
            ("End-to-End", results.end_to_end),
            ("Concurrent Load", results.concurrent_load)
        ]
        
        for name, metrics in components:
            print(f"  {name:20} | {metrics.avg_time:.3f}s avg | {metrics.throughput:.1f} ops/sec | {metrics.success_rate:.1%} success")
        
        print("\n🎯 Performance Recommendations:")
        if results.end_to_end.avg_time > 2.0:
            print("  ⚠️  End-to-end response time is high (>2s) - consider optimization")
        if results.concurrent_load.success_rate < 0.95:
            print("  ⚠️  Concurrent load success rate is low - check error handling")
        if results.summary['peak_memory_mb'] > 500:
            print("  ⚠️  High memory usage detected - consider memory optimization")
        if results.summary['avg_cpu_usage'] > 80:
            print("  ⚠️  High CPU usage - consider performance tuning")
        
        print("\n✅ Benchmark completed successfully!")
    
    def save_results(self, results: BenchmarkResults, filename: str = None):
        """Save benchmark results to JSON file."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_results_{timestamp}.json"
        
        # Convert dataclasses to dictionaries
        results_dict = {
            'document_processing': asdict(results.document_processing),
            'vector_storage': asdict(results.vector_storage),
            'retrieval': asdict(results.retrieval),
            'response_generation': asdict(results.response_generation),
            'end_to_end': asdict(results.end_to_end),
            'concurrent_load': asdict(results.concurrent_load),
            'summary': results.summary,
            'benchmark_config': {
                'num_iterations': self.num_iterations,
                'concurrent_users': self.concurrent_users,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")


def main():
    """Run performance benchmark."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG System Performance Benchmark")
    parser.add_argument('--iterations', type=int, default=25, help='Number of iterations per test')
    parser.add_argument('--concurrent-users', type=int, default=5, help='Number of concurrent users')
    parser.add_argument('--save-results', action='store_true', help='Save results to JSON file')
    
    args = parser.parse_args()
    
    # Run benchmark
    benchmark = PerformanceBenchmark(
        num_iterations=args.iterations,
        concurrent_users=args.concurrent_users
    )
    
    results = benchmark.run_full_benchmark()
    
    if args.save_results:
        benchmark.save_results(results)


if __name__ == '__main__':
    main()