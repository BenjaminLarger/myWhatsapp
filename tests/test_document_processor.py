"""
Unit tests for document processing functionality.

Tests the DocumentProcessor class for PDF processing,
text extraction, chunking, and metadata handling.
"""

import unittest
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.services.document_processor import DocumentProcessor


class TestDocumentProcessor(unittest.TestCase):
    """Test cases for DocumentProcessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = DocumentProcessor()
        
        # Create temporary directory for test files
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
        
        PARKING:
        - Free street parking available
        - Garage access with remote
        - Max 2 vehicles
        
        CHECKOUT:
        - Leave by 11 AM
        - Lock all doors
        - Leave keys on counter
        """
        
        # Create sample PDF content (mock)
        self.sample_pdf_path = os.path.join(self.temp_dir, "test_guide.pdf")
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test processor initialization with default parameters."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor()
            
            self.assertEqual(processor.chunk_size, 1000)
            self.assertEqual(processor.chunk_overlap, 200)
            self.assertEqual(processor.embedding_model, "text-embedding-ada-002")
        
    def test_initialization_with_params(self):
        """Test processor initialization with custom parameters."""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            processor = DocumentProcessor(
                chunk_size=500,
                chunk_overlap=100,
                embedding_model="text-embedding-3-small"
            )
            
            self.assertEqual(processor.chunk_size, 500)
            self.assertEqual(processor.chunk_overlap, 100)
            self.assertEqual(processor.embedding_model, "text-embedding-3-small")
    
    @patch('PyPDF2.PdfReader')
    def test_extract_text_from_pdf_success(self, mock_pdf_reader):
        """Test successful PDF text extraction."""
        # Mock PDF reader
        mock_page = Mock()
        mock_page.extract_text.return_value = self.sample_text
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader_instance
        
        # Test extraction
        result = self.processor.extract_text_from_pdf(self.sample_pdf_path)
        
        self.assertEqual(result, self.sample_text)
        mock_pdf_reader.assert_called_once()
    
    @patch('PyPDF2.PdfReader')
    def test_extract_text_from_pdf_error(self, mock_pdf_reader):
        """Test PDF text extraction error handling."""
        mock_pdf_reader.side_effect = Exception("PDF read error")
        
        with self.assertRaises(Exception) as context:
            self.processor.extract_text_from_pdf(self.sample_pdf_path)
        
        self.assertIn("PDF read error", str(context.exception))
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        dirty_text = """
        Welcome  to   our    Airbnb!
        
        
        
        This has    weird    spacing.
        
        Multiple
        
        
        line breaks.
        """
        
        clean_text = self.processor._clean_text(dirty_text)
        
        # Check that extra whitespace is removed
        self.assertNotIn("   ", clean_text)
        
        # Check that multiple line breaks are reduced
        self.assertNotIn("\n\n\n", clean_text)
        
        # Check that content is preserved
        self.assertIn("Welcome to our Airbnb!", clean_text)
        self.assertIn("This has weird spacing.", clean_text)
    
    def test_create_chunks_basic(self):
        """Test basic text chunking functionality."""
        chunks = self.processor._create_chunks(self.sample_text)
        
        # Should have at least one chunk
        self.assertGreater(len(chunks), 0)
        
        # Each chunk should not exceed max size
        for chunk in chunks:
            self.assertLessEqual(len(chunk), self.processor.chunk_size)
        
        # Chunks should not be too small
        for chunk in chunks:
            self.assertGreaterEqual(len(chunk), self.processor.min_chunk_size)
    
    def test_create_chunks_overlap(self):
        """Test that chunks have proper overlap."""
        long_text = "This is a sentence. " * 100  # Long repeated text
        chunks = self.processor._create_chunks(long_text)
        
        if len(chunks) > 1:
            # Check that there's overlap between consecutive chunks
            first_chunk_end = chunks[0][-50:]  # Last 50 chars
            second_chunk_start = chunks[1][:100]  # First 100 chars
            
            # Should have some common text due to overlap
            overlap_found = any(word in second_chunk_start for word in first_chunk_end.split() if len(word) > 3)
            self.assertTrue(overlap_found)
    
    def test_create_chunks_short_text(self):
        """Test chunking with text shorter than chunk size."""
        short_text = "This is a short text that fits in one chunk."
        chunks = self.processor._create_chunks(short_text)
        
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], short_text.strip())
    
    def test_extract_metadata(self):
        """Test metadata extraction from text."""
        metadata = self.processor._extract_metadata(self.sample_text, "test_guide.pdf")
        
        # Check basic metadata
        self.assertEqual(metadata['source'], "test_guide.pdf")
        self.assertIn('processing_date', metadata)
        self.assertIn('word_count', metadata)
        self.assertGreater(metadata['word_count'], 0)
        
        # Check topic extraction
        self.assertIn('topics', metadata)
        topics = metadata['topics']
        
        # Should detect key topics from the sample text
        self.assertIn('check-in', topics)
        self.assertIn('wifi', topics)
        self.assertIn('parking', topics)
        self.assertIn('checkout', topics)
    
    @patch.object(DocumentProcessor, '_extract_text_from_pdf')
    def test_process_document_success(self, mock_extract):
        """Test successful document processing."""
        mock_extract.return_value = self.sample_text
        
        result = self.processor.process_document(self.sample_pdf_path)
        
        # Check result type and structure
        self.assertIsInstance(result, ProcessingResult)
        
        # Check chunks were created
        self.assertGreater(len(result.chunks), 0)
        
        # Check metadata exists
        self.assertIsNotNone(result.metadata)
        self.assertEqual(result.metadata['source'], os.path.basename(self.sample_pdf_path))
        
        # Check success status
        self.assertTrue(result.success)
        self.assertIsNone(result.error)
    
    def test_process_document_file_not_found(self):
        """Test processing non-existent file."""
        result = self.processor.process_document("nonexistent_file.pdf")
        
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error)
        self.assertEqual(len(result.chunks), 0)
    
    @patch.object(DocumentProcessor, '_extract_text_from_pdf')
    def test_process_document_extraction_error(self, mock_extract):
        """Test processing with PDF extraction error."""
        mock_extract.side_effect = Exception("Corrupted PDF")
        
        result = self.processor.process_document(self.sample_pdf_path)
        
        self.assertFalse(result.success)
        self.assertIn("Corrupted PDF", result.error)
        self.assertEqual(len(result.chunks), 0)
    
    @patch.object(DocumentProcessor, '_extract_text_from_pdf')
    def test_process_document_empty_text(self, mock_extract):
        """Test processing document with no extractable text."""
        mock_extract.return_value = ""
        
        result = self.processor.process_document(self.sample_pdf_path)
        
        self.assertFalse(result.success)
        self.assertIn("No text content", result.error)
        self.assertEqual(len(result.chunks), 0)
    
    def test_process_multiple_documents(self):
        """Test processing multiple documents."""
        # Create multiple sample files
        files = []
        for i in range(3):
            file_path = os.path.join(self.temp_dir, f"test_{i}.pdf")
            files.append(file_path)
        
        with patch.object(self.processor, '_extract_text_from_pdf') as mock_extract:
            mock_extract.return_value = self.sample_text
            
            results = [self.processor.process_document(f) for f in files]
        
        # All should succeed
        for result in results:
            self.assertTrue(result.success)
            self.assertGreater(len(result.chunks), 0)
        
        # Should have different source names
        sources = [r.metadata['source'] for r in results]
        self.assertEqual(len(set(sources)), 3)  # All unique
    
    def test_chunk_content_quality(self):
        """Test that chunks maintain meaningful content."""
        chunks = self.processor._create_chunks(self.sample_text)
        
        for chunk in chunks:
            # Chunks should have meaningful content (not just whitespace)
            self.assertGreater(len(chunk.strip()), 10)
            
            # Should contain some alphabetic characters
            self.assertTrue(any(c.isalpha() for c in chunk))
    
    def test_metadata_topic_detection_accuracy(self):
        """Test accuracy of topic detection in metadata."""
        # Test with specific content
        check_in_text = "Check in at 3 PM using the lockbox code. The key is in the lockbox by the front door."
        wifi_text = "The WiFi network is 'GuestNetwork' and the password is 'welcome123'."
        parking_text = "Parking is available in the driveway. You can park up to 2 cars."
        
        check_in_metadata = self.processor._extract_metadata(check_in_text, "checkin.pdf")
        wifi_metadata = self.processor._extract_metadata(wifi_text, "wifi.pdf")
        parking_metadata = self.processor._extract_metadata(parking_text, "parking.pdf")
        
        # Check topic detection
        self.assertIn('check-in', check_in_metadata['topics'])
        self.assertIn('wifi', wifi_metadata['topics'])
        self.assertIn('parking', parking_metadata['topics'])


class TestProcessingResult(unittest.TestCase):
    """Test cases for ProcessingResult data class."""
    
    def test_processing_result_creation(self):
        """Test ProcessingResult creation and attributes."""
        chunks = ["chunk1", "chunk2"]
        metadata = {"source": "test.pdf"}
        
        result = ProcessingResult(
            chunks=chunks,
            metadata=metadata,
            success=True,
            error=None
        )
        
        self.assertEqual(result.chunks, chunks)
        self.assertEqual(result.metadata, metadata)
        self.assertTrue(result.success)
        self.assertIsNone(result.error)
    
    def test_processing_result_error(self):
        """Test ProcessingResult for error cases."""
        result = ProcessingResult(
            chunks=[],
            metadata={},
            success=False,
            error="Test error message"
        )
        
        self.assertEqual(result.chunks, [])
        self.assertEqual(result.metadata, {})
        self.assertFalse(result.success)
        self.assertEqual(result.error, "Test error message")


if __name__ == '__main__':
    unittest.main()