"""
Test runner for comprehensive testing suite.

Provides utilities to run all tests with proper configuration,
reporting, and integration with CI/CD systems.
"""

import unittest
import sys
import os
import time
import json
from io import StringIO
from typing import List, Dict, Any, Optional
import argparse

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Test modules
from test_document_processor_simple import TestDocumentProcessor
from test_rag_pipeline import (
    TestVectorStore, TestSemanticRetriever, TestRAGResponseGenerator,
    TestLangGraphWorkflow, TestRAGService, TestRAGPipelinePerformance
)
from test_whatsapp_integration import (
    TestWhatsAppWebhook, TestWhatsAppMessageProcessing,
    TestWhatsAppMessageSending, TestRAGIntegration,
    TestEndToEndWhatsAppFlow
)
from performance_benchmark import PerformanceBenchmark


class TestResults:
    """Container for test execution results."""
    
    def __init__(self):
        self.total_tests = 0
        self.passed_tests = 0
        self.failed_tests = 0
        self.error_tests = 0
        self.skipped_tests = 0
        self.execution_time = 0.0
        self.failures = []
        self.errors = []
        self.coverage_report = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary for JSON serialization."""
        return {
            'total_tests': self.total_tests,
            'passed_tests': self.passed_tests,
            'failed_tests': self.failed_tests,
            'error_tests': self.error_tests,
            'skipped_tests': self.skipped_tests,
            'execution_time': self.execution_time,
            'success_rate': self.passed_tests / self.total_tests if self.total_tests > 0 else 0,
            'failures': [str(f) for f in self.failures],
            'errors': [str(e) for e in self.errors],
            'coverage_report': self.coverage_report
        }


class ColoredTextTestResult(unittest.TextTestResult):
    """Test result class with colored output."""
    
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.test_results = TestResults()
    
    def startTest(self, test):
        super().startTest(test)
        self.test_results.total_tests += 1
    
    def addSuccess(self, test):
        super().addSuccess(test)
        self.test_results.passed_tests += 1
        if self.verbosity > 1:
            self.stream.write(f"✅ {test._testMethodName} ... ")
            self.stream.write("PASS\n")
    
    def addError(self, test, err):
        super().addError(test, err)
        self.test_results.error_tests += 1
        self.test_results.errors.append(err[1])
        if self.verbosity > 0:
            self.stream.write(f"❌ {test._testMethodName} ... ")
            self.stream.write("ERROR\n")
    
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.test_results.failed_tests += 1
        self.test_results.failures.append(err[1])
        if self.verbosity > 0:
            self.stream.write(f"❌ {test._testMethodName} ... ")
            self.stream.write("FAIL\n")
    
    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.test_results.skipped_tests += 1
        if self.verbosity > 1:
            self.stream.write(f"⚠️  {test._testMethodName} ... ")
            self.stream.write(f"SKIPPED ({reason})\n")


class TestSuite:
    """Comprehensive test suite manager."""
    
    def __init__(self, verbosity: int = 2):
        self.verbosity = verbosity
        self.results = TestResults()
    
    def discover_tests(self, test_categories: Optional[List[str]] = None) -> unittest.TestSuite:
        """Discover and organize tests by category."""
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        
        # Define test categories
        test_modules = {
            'document_processing': [
                TestDocumentProcessor
            ],
            'rag_pipeline': [
                TestVectorStore,
                TestSemanticRetriever, 
                TestRAGResponseGenerator,
                TestLangGraphWorkflow,
                TestRAGService
            ],
            'whatsapp_integration': [
                TestWhatsAppWebhook,
                TestWhatsAppMessageProcessing,
                TestWhatsAppMessageSending,
                TestRAGIntegration,
                TestEndToEndWhatsAppFlow
            ],
            'performance': [
                TestRAGPipelinePerformance
            ]
        }
        
        # Add tests based on categories
        if test_categories is None:
            test_categories = list(test_modules.keys())
        
        for category in test_categories:
            if category in test_modules:
                print(f"\n📂 Loading {category} tests...")
                for test_class in test_modules[category]:
                    tests = loader.loadTestsFromTestCase(test_class)
                    suite.addTests(tests)
                    print(f"  ✅ Added {tests.countTestCases()} tests from {test_class.__name__}")
        
        return suite
    
    def run_tests(self, 
                  test_categories: Optional[List[str]] = None,
                  failfast: bool = False,
                  buffer: bool = True) -> TestResults:
        """Run test suite with specified configuration."""
        print("🚀 Starting comprehensive test suite...")
        print("=" * 60)
        
        # Discover tests
        suite = self.discover_tests(test_categories)
        total_tests = suite.countTestCases()
        
        print(f"📊 Total tests discovered: {total_tests}")
        if test_categories:
            print(f"📋 Test categories: {', '.join(test_categories)}")
        
        # Configure test runner
        stream = StringIO() if buffer else sys.stdout
        runner = unittest.TextTestRunner(
            stream=stream,
            verbosity=self.verbosity,
            failfast=failfast,
            resultclass=ColoredTextTestResult
        )
        
        # Run tests
        start_time = time.time()
        print(f"\n🏃‍♂️ Running tests...")
        print("-" * 40)
        
        result = runner.run(suite)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Process results
        if hasattr(result, 'test_results'):
            self.results = result.test_results
        else:
            # Fallback for standard test results
            self.results.total_tests = result.testsRun
            self.results.failed_tests = len(result.failures)
            self.results.error_tests = len(result.errors)
            self.results.passed_tests = (result.testsRun - 
                                       len(result.failures) - 
                                       len(result.errors))
        
        self.results.execution_time = execution_time
        
        # Print results to stdout if buffered
        if buffer:
            print(stream.getvalue())
        
        self._print_summary()
        return self.results
    
    def _print_summary(self):
        """Print test execution summary."""
        print("\n" + "=" * 60)
        print("📊 TEST EXECUTION SUMMARY")
        print("=" * 60)
        
        # Overall statistics
        total = self.results.total_tests
        passed = self.results.passed_tests
        failed = self.results.failed_tests
        errors = self.results.error_tests
        skipped = self.results.skipped_tests
        
        print(f"📈 Total Tests: {total}")
        print(f"✅ Passed: {passed} ({passed/total*100:.1f}%)" if total > 0 else "✅ Passed: 0")
        print(f"❌ Failed: {failed} ({failed/total*100:.1f}%)" if total > 0 else "❌ Failed: 0")
        print(f"💥 Errors: {errors} ({errors/total*100:.1f}%)" if total > 0 else "💥 Errors: 0")
        if skipped > 0:
            print(f"⚠️  Skipped: {skipped} ({skipped/total*100:.1f}%)")
        
        print(f"⏱️  Execution Time: {self.results.execution_time:.2f}s")
        
        # Success rate
        success_rate = passed / total if total > 0 else 0
        if success_rate >= 0.95:
            print(f"🎉 Success Rate: {success_rate:.1%} - Excellent!")
        elif success_rate >= 0.85:
            print(f"👍 Success Rate: {success_rate:.1%} - Good")
        elif success_rate >= 0.70:
            print(f"⚠️  Success Rate: {success_rate:.1%} - Needs Improvement")
        else:
            print(f"🚨 Success Rate: {success_rate:.1%} - Critical Issues")
        
        # Failure details
        if self.results.failures or self.results.errors:
            print("\n🔍 Issue Details:")
            if self.results.failures:
                print("  Failures:")
                for i, failure in enumerate(self.results.failures[:3], 1):
                    print(f"    {i}. {failure}")
                if len(self.results.failures) > 3:
                    print(f"    ... and {len(self.results.failures) - 3} more")
            
            if self.results.errors:
                print("  Errors:")
                for i, error in enumerate(self.results.errors[:3], 1):
                    print(f"    {i}. {error}")
                if len(self.results.errors) > 3:
                    print(f"    ... and {len(self.results.errors) - 3} more")
    
    def save_results(self, filename: str = None):
        """Save test results to JSON file."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"test_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results.to_dict(), f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")


def run_performance_benchmark(args):
    """Run performance benchmark."""
    print("🚀 Running performance benchmark...")
    
    benchmark = PerformanceBenchmark(
        num_iterations=args.benchmark_iterations,
        concurrent_users=args.concurrent_users
    )
    
    results = benchmark.run_full_benchmark()
    
    if args.save_results:
        benchmark.save_results(results)
    
    return results


def main():
    """Main test runner entry point."""
    parser = argparse.ArgumentParser(description="WhatsApp RAG System Test Suite")
    
    # Test configuration
    parser.add_argument('--categories', nargs='+', 
                       choices=['document_processing', 'rag_pipeline', 'whatsapp_integration', 'performance', 'all'],
                       default=['all'],
                       help='Test categories to run')
    parser.add_argument('--verbosity', type=int, default=2, choices=[0, 1, 2],
                       help='Test output verbosity level')
    parser.add_argument('--failfast', action='store_true',
                       help='Stop on first failure')
    parser.add_argument('--no-buffer', action='store_true',
                       help='Disable output buffering')
    
    # Benchmark options
    parser.add_argument('--benchmark', action='store_true',
                       help='Run performance benchmark')
    parser.add_argument('--benchmark-iterations', type=int, default=25,
                       help='Number of benchmark iterations')
    parser.add_argument('--concurrent-users', type=int, default=5,
                       help='Number of concurrent users for load testing')
    
    # Output options
    parser.add_argument('--save-results', action='store_true',
                       help='Save results to JSON file')
    parser.add_argument('--junit-xml', type=str,
                       help='Save results in JUnit XML format')
    
    args = parser.parse_args()
    
    # Handle 'all' category
    if 'all' in args.categories:
        args.categories = ['document_processing', 'rag_pipeline', 'whatsapp_integration', 'performance']
    
    # Run tests
    if not args.benchmark:
        test_suite = TestSuite(verbosity=args.verbosity)
        results = test_suite.run_tests(
            test_categories=args.categories,
            failfast=args.failfast,
            buffer=not args.no_buffer
        )
        
        if args.save_results:
            test_suite.save_results()
        
        # Exit with error code if tests failed
        if results.failed_tests > 0 or results.error_tests > 0:
            sys.exit(1)
    
    # Run benchmark
    if args.benchmark:
        benchmark_results = run_performance_benchmark(args)
        
        # Exit with error if benchmark shows poor performance
        if benchmark_results.end_to_end.success_rate < 0.9:
            print("⚠️  Benchmark indicates performance issues")
            sys.exit(1)
    
    print("\n🎉 All tests completed successfully!")


if __name__ == '__main__':
    main()