# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an advanced WhatsApp bot built with Flask and Python that integrates with Meta's WhatsApp Cloud API, OpenAI, and sophisticated RAG (Retrieval-Augmented Generation) capabilities. The bot receives webhook events from WhatsApp, processes incoming messages using LangGraph workflows, and responds with AI-generated content enhanced by document retrieval and semantic search. The system supports persistent conversations, document processing, and vector-based information retrieval.

## Development Commands

### Environment Setup
```bash
# Install dependencies (preferably in virtual environment)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or .venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Set up environment variables (copy from example.env)
cp example.env .env
# Edit .env with your actual values

# Run tests to ensure everything is working
python -m pytest tests/
```

### Running the Application
```bash
# Start the Flask development server
python run.py
# App will run on http://0.0.0.0:8000

# For webhook testing with ngrok (required for WhatsApp integration)
ngrok http 8000 --domain your-domain.ngrok-free.app
```

### Quick Testing
```bash
# Test WhatsApp API connection
python start/whatsapp_quickstart.py

# Test OpenAI Assistant integration
python start/assistants_quickstart.py

# Run comprehensive test suite
python -m pytest tests/ -v

# Run specific RAG pipeline tests
python -m pytest tests/test_rag_pipeline.py -v

# Run performance benchmarks
python tests/performance_benchmark.py
```

## Architecture Overview

### Core Application Structure
- **Flask Application Factory**: `app/__init__.py` creates the Flask app with blueprints
- **Webhook Handler**: `app/views.py` processes WhatsApp webhook events (GET for verification, POST for messages)
- **Configuration**: `app/config.py` loads environment variables and configures logging
- **WhatsApp Utils**: `app/utils/whatsapp_utils.py` handles message processing and API calls
- **Security**: `app/decorators/security.py` validates webhook signatures from Meta

### RAG & AI Services
- **LangGraph Workflow**: `app/services/langgraph_workflow.py` orchestrates conversation flow with RAG capabilities
- **RAG Service**: `app/services/rag_service.py` main RAG service integrator
- **RAG Generator**: `app/services/rag_generator.py` generates responses using retrieved context
- **Document Processor**: `app/services/document_processor.py` processes and chunks documents for RAG
- **Vector Store**: `app/services/vector_store.py` manages vector embeddings and similarity search
- **Retriever**: `app/services/retriever.py` handles semantic document retrieval
- **RAG Document Service**: `app/services/rag_document_service.py` manages document indexing and retrieval
- **State Manager**: `app/services/state_manager.py` manages conversation state and context
- **Conversation Manager**: `app/services/conversation_manager.py` handles conversation flow and history
- **OpenAI Service**: `app/services/openai_service.py` manages AI assistant interactions with thread persistence

### Enhanced Message Flow (RAG-Enabled)
1. WhatsApp sends webhook event to `/webhook` endpoint
2. Security decorator validates Meta signature using APP_SECRET
3. `handle_message()` processes valid WhatsApp messages
4. LangGraph workflow orchestrates the RAG pipeline:
   - **State Management**: Current conversation context loaded
   - **Document Retrieval**: Semantic search for relevant documents
   - **Context Integration**: Retrieved documents combined with conversation history
   - **Response Generation**: AI generates contextualized response
   - **State Persistence**: Updated conversation state saved
5. Response sent back via WhatsApp Cloud API

### Key Integration Points
- **Meta WhatsApp Cloud API**: For sending/receiving messages via Graph API
- **OpenAI API**: For embeddings, chat completions, and AI responses
- **LangGraph**: For workflow orchestration and conversation management
- **Vector Database**: Local vector storage for document embeddings
- **Thread Persistence**: Uses shelve database to maintain conversation context per `wa_id`
- **Document Storage**: File-based document storage with vector indexing

## Required Environment Variables

Essential variables in `.env`:
- `ACCESS_TOKEN`: Meta system user token or 24-hour token
- `APP_SECRET`: Used for webhook signature validation
- `VERIFY_TOKEN`: Custom token for webhook verification
- `PHONE_NUMBER_ID`: WhatsApp business phone number ID
- `RECIPIENT_WAID`: Target WhatsApp number for testing
- `VERSION`: Meta Graph API version (currently v18.0)
- `OPENAI_API_KEY`: For AI responses
- `OPENAI_ASSISTANT_ID`: Pre-configured OpenAI assistant

## Development Notes

### WhatsApp Integration Requirements
- **ngrok with static domain**: Meta requires HTTPS with valid certificate for webhook
- **Webhook verification**: Must respond to GET requests with challenge token
- **Template message first**: Initial messages to users must use approved templates
- **Signature validation**: All webhook payloads are signed with APP_SECRET

### RAG-Enhanced AI Response System
- **LangGraph Workflow**: Sophisticated conversation orchestration with state management
- **Document Processing**: Automatic chunking and embedding of knowledge base documents
- **Semantic Retrieval**: Vector similarity search for relevant context
- **Context-Aware Generation**: AI responses enhanced with retrieved document context
- **Conversation Memory**: Persistent conversation threads with full context retention
- **Fallback Support**: Graceful degradation to simple responses if RAG pipeline fails

### Testing Strategy
- Use `start/whatsapp_quickstart.py` to test API connectivity
- Test webhook locally with ngrok tunnel
- **Unit Tests**: Comprehensive test suite in `tests/` directory
- **RAG Pipeline Tests**: Specific tests for document processing and retrieval
- **Integration Tests**: End-to-end WhatsApp and RAG integration tests
- **Performance Tests**: Benchmarking tools for RAG performance evaluation
- Meta provides test phone numbers for development
- Production requires verified business phone number

### Security Features
- HMAC-SHA256 signature validation on all webhooks
- Environment variable isolation for secrets
- Request timeout handling
- Proper error responses for invalid requests

## File Structure Context

```
app/
├── __init__.py                    # Flask app factory
├── config.py                      # Environment and logging config
├── views.py                       # Webhook routes and message handling
├── decorators/
│   └── security.py                # Webhook signature validation
├── services/
│   ├── openai_service.py          # OpenAI Assistants integration
│   ├── langgraph_workflow.py      # LangGraph workflow orchestration
│   ├── rag_service.py             # Main RAG service coordinator
│   ├── rag_generator.py           # RAG response generation
│   ├── document_processor.py      # Document chunking and processing
│   ├── vector_store.py            # Vector database management
│   ├── retriever.py               # Semantic document retrieval
│   ├── rag_document_service.py    # Document indexing service
│   ├── state_manager.py           # Conversation state management
│   └── conversation_manager.py    # Conversation flow control
└── utils/
    └── whatsapp_utils.py          # WhatsApp API utilities

start/                             # Testing and quickstart scripts
data/
├── documents/                     # Knowledge base documents for RAG
└── vector_db/                     # Vector database storage
docs/                              # Additional documentation
tests/
├── test_rag_pipeline.py           # RAG pipeline tests
├── test_langgraph_workflow.py     # Workflow tests
├── test_whatsapp_rag_integration.py # Integration tests
├── performance_benchmark.py       # Performance testing
└── ...                           # Additional test files
threads_db                         # SQLite database for conversation persistence
```

## Dependencies

Key Python packages used:
- **Flask**: Web framework for webhook handling
- **python-dotenv**: Environment variable management
- **openai**: OpenAI API integration for embeddings and chat
- **aiohttp**: Async HTTP client
- **requests**: HTTP client for WhatsApp API
- **langgraph**: Workflow orchestration framework
- **langchain-core**: Core LangChain components for RAG
- **Additional dependencies**: Various scientific computing and NLP libraries