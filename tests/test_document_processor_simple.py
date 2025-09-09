"""
Simplified unit tests for document processing functionality.
Tests the actual DocumentProcessor implementation.
"""

import unittest
import tempfile
import os
from unittest.mock import Mock, patch
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.services.document_processor import DocumentProcessor, process_airbnb_faq


class TestDocumentProcessor(unittest.TestCase):
    """Test cases for DocumentProcessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Sample text content
        self.sample_text = """
        Welcome to our Airbnb property! This is a comprehensive guide for guests.
        
        CHECK-IN INSTRUCTIONS:
        - Arrive after 3 PM
        - Use the lockbox code 1234
        - Key is under the mat
        
        WIFI INFORMATION:
        - Network: AirbnbGuest
        - Password: welcome123
        - Speed: 100 Mbps
        """
        
        self.sample_pdf_path = os.path.join(self.temp_dir, "test_guide.pdf")
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test processor initialization."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor()
            
            self.assertEqual(processor.chunk_size, 1000)
            self.assertEqual(processor.chunk_overlap, 200)
            self.assertEqual(processor.embedding_model, "text-embedding-ada-002")
    
    def test_initialization_missing_api_key(self):
        """Test initialization fails without API key."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                DocumentProcessor()
    
    @patch('PyPDF2.PdfReader')
    def test_extract_text_from_pdf_success(self, mock_pdf_reader):
        """Test successful PDF text extraction."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor()
            
            # Mock PDF reader
            mock_page = Mock()
            mock_page.extract_text.return_value = self.sample_text
            
            mock_reader_instance = Mock()
            mock_reader_instance.pages = [mock_page]
            mock_pdf_reader.return_value = mock_reader_instance
            
            # Test extraction
            result = processor.extract_text_from_pdf(self.sample_pdf_path)
            
            self.assertEqual(result, self.sample_text)
            mock_pdf_reader.assert_called_once()
    
    def test_chunk_text(self):
        """Test text chunking functionality."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor()
            
            chunks = processor.chunk_text(self.sample_text)
            
            # Should have at least one chunk
            self.assertGreater(len(chunks), 0)
            
            # Each chunk should be a dictionary with required keys
            for chunk in chunks:
                self.assertIn('text', chunk)
                self.assertIn('chunk_id', chunk)
                self.assertIn('chunk_size', chunk)
                self.assertIn('source', chunk)
                self.assertEqual(chunk['source'], 'airbnb-faq.pdf')
    
    @patch('app.services.document_processor.OpenAIEmbeddings')
    def test_generate_embeddings(self, mock_embeddings_class):
        """Test embedding generation."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            # Mock embeddings
            mock_embeddings = Mock()
            mock_embeddings.embed_documents.return_value = [[0.1] * 1536, [0.2] * 1536]
            mock_embeddings_class.return_value = mock_embeddings
            
            processor = DocumentProcessor()
            
            # Prepare test chunks
            test_chunks = [
                {'text': 'Chunk 1', 'chunk_id': 0, 'chunk_size': 7, 'source': 'test.pdf'},
                {'text': 'Chunk 2', 'chunk_id': 1, 'chunk_size': 7, 'source': 'test.pdf'}
            ]
            
            # Generate embeddings
            result_chunks = processor.generate_embeddings(test_chunks)
            
            # Verify embeddings were added
            self.assertEqual(len(result_chunks), 2)
            for chunk in result_chunks:
                self.assertIn('embedding', chunk)
                self.assertIn('embedding_model', chunk)
                self.assertEqual(len(chunk['embedding']), 1536)
                self.assertEqual(chunk['embedding_model'], 'text-embedding-ada-002')
    
    @patch('PyPDF2.PdfReader')
    @patch('app.services.document_processor.OpenAIEmbeddings')
    def test_process_pdf_complete(self, mock_embeddings_class, mock_pdf_reader):
        """Test complete PDF processing pipeline."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            # Mock PDF reader
            mock_page = Mock()
            mock_page.extract_text.return_value = self.sample_text
            mock_reader_instance = Mock()
            mock_reader_instance.pages = [mock_page]
            mock_pdf_reader.return_value = mock_reader_instance
            
            # Mock embeddings
            mock_embeddings = Mock()
            mock_embeddings.embed_documents.return_value = [[0.1] * 1536]
            mock_embeddings_class.return_value = mock_embeddings
            
            processor = DocumentProcessor()
            
            # Process PDF
            result = processor.process_pdf(self.sample_pdf_path)
            
            # Verify result structure
            self.assertIsInstance(result, list)
            self.assertGreater(len(result), 0)
            
            # Check first chunk structure
            first_chunk = result[0]
            self.assertIn('text', first_chunk)
            self.assertIn('embedding', first_chunk)
            self.assertIn('chunk_id', first_chunk)
            self.assertIn('source', first_chunk)
    
    def test_process_pdf_no_text(self):
        """Test processing PDF with no text content."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor()
            
            with patch.object(processor, 'extract_text_from_pdf', return_value=""):
                with self.assertRaises(Exception) as context:
                    processor.process_pdf(self.sample_pdf_path)
                
                self.assertIn("No text content", str(context.exception))
    
    @patch('os.path.join')
    @patch('app.services.document_processor.DocumentProcessor.process_pdf')
    def test_process_airbnb_faq(self, mock_process_pdf, mock_join):
        """Test convenience function for processing Airbnb FAQ."""
        mock_join.return_value = "/fake/path/airbnb-faq.pdf"
        mock_process_pdf.return_value = [{'text': 'FAQ content', 'embedding': [0.1] * 1536}]
        
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            result = process_airbnb_faq()
            
            self.assertIsInstance(result, list)
            self.assertGreater(len(result), 0)
            mock_process_pdf.assert_called_once()


if __name__ == '__main__':
    unittest.main()