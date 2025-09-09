"""
Test package for WhatsApp RAG system.

This package contains comprehensive tests for:
- Document processing and vectorization
- RAG pipeline functionality  
- WhatsApp integration
- Performance benchmarking
"""

import os
import sys

# Add the app directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))