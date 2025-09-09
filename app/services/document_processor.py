import logging
import os
from typing import List, Dict, Any
from pathlib import Path

import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

class DocumentProcessor:
    """
    Document processor for PDF files with chunking and embedding capabilities.
    Processes the Airbnb FAQ PDF and prepares it for vector storage.
    """
    
    def __init__(self, 
                 chunk_size: int = 1000, 
                 chunk_overlap: int = 200,
                 embedding_model: str = "text-embedding-ada-002"):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
            embedding_model: OpenAI embedding model to use
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize embeddings
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
            
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            api_key=api_key
        )
        
        logging.info(f"DocumentProcessor initialized with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text content from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text content as string
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF reading fails
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            text_content = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                logging.info(f"Processing PDF with {num_pages} pages: {pdf_path}")
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    text_content += page_text + "\n"
                    
            logging.info(f"Extracted {len(text_content)} characters from PDF")
            return text_content.strip()
            
        except Exception as e:
            logging.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: Input text to be chunked
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        try:
            # Split text into chunks
            text_chunks = self.text_splitter.split_text(text)
            
            # Create chunk dictionaries with metadata
            chunks_with_metadata = []
            for i, chunk in enumerate(text_chunks):
                chunk_dict = {
                    "text": chunk,
                    "chunk_id": i,
                    "chunk_size": len(chunk),
                    "source": "airbnb-faq.pdf"
                }
                chunks_with_metadata.append(chunk_dict)
            
            logging.info(f"Text split into {len(chunks_with_metadata)} chunks")
            return chunks_with_metadata
            
        except Exception as e:
            logging.error(f"Error chunking text: {str(e)}")
            raise Exception(f"Failed to chunk text: {str(e)}")
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for text chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            List of chunk dictionaries with embeddings added
        """
        try:
            # Extract text from chunks for embedding
            texts = [chunk["text"] for chunk in chunks]
            
            logging.info(f"Generating embeddings for {len(texts)} chunks...")
            
            # Generate embeddings in batch
            embeddings_list = self.embeddings.embed_documents(texts)
            
            # Add embeddings to chunk dictionaries
            for i, embedding in enumerate(embeddings_list):
                chunks[i]["embedding"] = embedding
                chunks[i]["embedding_model"] = self.embedding_model
            
            logging.info(f"Successfully generated embeddings for {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logging.error(f"Error generating embeddings: {str(e)}")
            raise Exception(f"Failed to generate embeddings: {str(e)}")
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Complete pipeline: extract text from PDF, chunk it, and generate embeddings.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of processed chunks with embeddings and metadata
        """
        logging.info(f"Starting complete PDF processing pipeline for: {pdf_path}")
        
        try:
            # Step 1: Extract text from PDF
            text_content = self.extract_text_from_pdf(pdf_path)
            
            if not text_content:
                raise ValueError("No text content extracted from PDF")
            
            # Step 2: Chunk the text
            chunks = self.chunk_text(text_content)
            
            if not chunks:
                raise ValueError("No chunks created from text")
            
            # Step 3: Generate embeddings
            processed_chunks = self.generate_embeddings(chunks)
            
            logging.info(f"PDF processing complete. Created {len(processed_chunks)} chunks with embeddings")
            return processed_chunks
            
        except Exception as e:
            logging.error(f"Error in PDF processing pipeline: {str(e)}")
            raise Exception(f"PDF processing failed: {str(e)}")

def process_airbnb_faq() -> List[Dict[str, Any]]:
    """
    Convenience function to process the Airbnb FAQ PDF.
    
    Returns:
        List of processed chunks with embeddings and metadata
    """
    # Get PDF path relative to project root
    project_root = Path(__file__).parent.parent.parent
    pdf_path = os.path.join(project_root, "data", "airbnb-faq.pdf")
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # Process the PDF
    return processor.process_pdf(pdf_path)