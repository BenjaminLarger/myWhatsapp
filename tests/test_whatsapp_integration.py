"""
Comprehensive WhatsApp integration tests.

Tests the complete integration between WhatsApp webhook handling,
message processing, RAG system, and response delivery.
"""

import unittest
import json
import tempfile
import os
import sys
from unittest.mock import Mock, patch, MagicMock
import hmac
import hashlib

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import app components
from app import create_app
from app.utils.whatsapp_utils import (
    process_whatsapp_message,
    send_message,
    generate_response,
    is_valid_whatsapp_message
)
from app.decorators.security import validate_signature


class TestWhatsAppWebhook(unittest.TestCase):
    """Test cases for WhatsApp webhook handling."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create test Flask app
        self.app = create_app()
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        
        # Set test environment variables
        os.environ['VERIFY_TOKEN'] = 'test_verify_token'
        os.environ['APP_SECRET'] = 'test_app_secret'
        os.environ['ACCESS_TOKEN'] = 'test_access_token'
        os.environ['PHONE_NUMBER_ID'] = '123456789'
        
        # Sample webhook data
        self.valid_webhook_data = {
            "object": "whatsapp_business_account",
            "entry": [{
                "id": "WHATSAPP_BUSINESS_ACCOUNT_ID",
                "changes": [{
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {
                            "display_phone_number": "15550559999",
                            "phone_number_id": "123456789"
                        },
                        "messages": [{
                            "from": "16315551234",
                            "id": "wamid.HBgLMTYzMTU1NTEyMzQVAgA",
                            "timestamp": "1678901234",
                            "text": {
                                "body": "What time is check-in?"
                            },
                            "type": "text"
                        }]
                    },
                    "field": "messages"
                }]
            }]
        }
        
        self.status_webhook_data = {
            "object": "whatsapp_business_account",
            "entry": [{
                "id": "WHATSAPP_BUSINESS_ACCOUNT_ID", 
                "changes": [{
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {
                            "display_phone_number": "15550559999",
                            "phone_number_id": "123456789"
                        },
                        "statuses": [{
                            "id": "wamid.HBgLMTYzMTU1NTEyMzQVAgA",
                            "status": "delivered",
                            "timestamp": "1678901234",
                            "recipient_id": "16315551234"
                        }]
                    },
                    "field": "messages"
                }]
            }]
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        self.app_context.pop()
        
        # Clean up environment variables
        for key in ['VERIFY_TOKEN', 'APP_SECRET', 'ACCESS_TOKEN', 'PHONE_NUMBER_ID']:
            if key in os.environ:
                del os.environ[key]
    
    def generate_signature(self, payload):
        """Generate valid HMAC signature for webhook payload."""
        app_secret = os.environ.get('APP_SECRET', 'test_app_secret')
        signature = hmac.new(
            app_secret.encode('utf-8'),
            payload.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        return f"sha256={signature}"
    
    def test_webhook_verification_get_valid_token(self):
        """Test webhook verification with valid verify token."""
        response = self.client.get('/webhook?hub.mode=subscribe&hub.challenge=test_challenge&hub.verify_token=test_verify_token')
        
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.decode(), 'test_challenge')
    
    def test_webhook_verification_get_invalid_token(self):
        """Test webhook verification with invalid verify token."""
        response = self.client.get('/webhook?hub.mode=subscribe&hub.challenge=test_challenge&hub.verify_token=wrong_token')
        
        self.assertEqual(response.status_code, 403)
    
    def test_webhook_verification_get_missing_params(self):
        """Test webhook verification with missing parameters."""
        response = self.client.get('/webhook?hub.mode=subscribe')
        
        self.assertEqual(response.status_code, 400)
    
    @patch('app.utils.whatsapp_utils.process_whatsapp_message')
    def test_webhook_post_valid_message(self, mock_process):
        """Test webhook POST with valid message."""
        payload = json.dumps(self.valid_webhook_data)
        signature = self.generate_signature(payload)
        
        response = self.client.post(
            '/webhook',
            data=payload,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature}
        )
        
        self.assertEqual(response.status_code, 200)
        mock_process.assert_called_once()
    
    def test_webhook_post_invalid_signature(self):
        """Test webhook POST with invalid signature."""
        payload = json.dumps(self.valid_webhook_data)
        
        response = self.client.post(
            '/webhook',
            data=payload,
            content_type='application/json',
            headers={'X-Hub-Signature-256': 'sha256=invalid_signature'}
        )
        
        self.assertEqual(response.status_code, 403)
    
    def test_webhook_post_status_update(self):
        """Test webhook POST with status update (should be ignored)."""
        payload = json.dumps(self.status_webhook_data)
        signature = self.generate_signature(payload)
        
        response = self.client.post(
            '/webhook',
            data=payload,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature}
        )
        
        self.assertEqual(response.status_code, 200)
    
    def test_webhook_post_malformed_json(self):
        """Test webhook POST with malformed JSON."""
        payload = '{"invalid": json}'
        signature = self.generate_signature(payload)
        
        response = self.client.post(
            '/webhook',
            data=payload,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature}
        )
        
        self.assertEqual(response.status_code, 400)


class TestWhatsAppMessageProcessing(unittest.TestCase):
    """Test cases for WhatsApp message processing."""
    
    def setUp(self):
        """Set up test fixtures."""
        os.environ['ACCESS_TOKEN'] = 'test_access_token'
        os.environ['PHONE_NUMBER_ID'] = '123456789'
        
        self.sample_message = {
            "from": "16315551234",
            "id": "wamid.HBgLMTYzMTU1NTEyMzQVAgA",
            "timestamp": "1678901234",
            "text": {
                "body": "What time is check-in?"
            },
            "type": "text"
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        for key in ['ACCESS_TOKEN', 'PHONE_NUMBER_ID']:
            if key in os.environ:
                del os.environ[key]
    
    def test_is_valid_whatsapp_message_valid_text(self):
        """Test validation of valid text message."""
        self.assertTrue(is_valid_whatsapp_message(self.sample_message))
    
    def test_is_valid_whatsapp_message_missing_fields(self):
        """Test validation with missing required fields."""
        invalid_message = {"from": "16315551234", "type": "text"}
        self.assertFalse(is_valid_whatsapp_message(invalid_message))
    
    def test_is_valid_whatsapp_message_unsupported_type(self):
        """Test validation with unsupported message type."""
        invalid_message = {
            "from": "16315551234",
            "id": "test_id",
            "timestamp": "1678901234",
            "type": "image"
        }
        self.assertFalse(is_valid_whatsapp_message(invalid_message))
    
    @patch('app.utils.whatsapp_utils.send_message')
    @patch('app.utils.whatsapp_utils.generate_response')
    def test_process_whatsapp_message_success(self, mock_generate, mock_send):
        """Test successful message processing."""
        # Mock response generation
        mock_generate.return_value = "Check-in is at 3 PM!"
        mock_send.return_value = True
        
        # Process message
        result = process_whatsapp_message(self.sample_message)
        
        # Verify processing
        self.assertTrue(result)
        mock_generate.assert_called_once_with("What time is check-in?", "16315551234")
        mock_send.assert_called_once_with("16315551234", "Check-in is at 3 PM!")
    
    @patch('app.utils.whatsapp_utils.send_message')
    @patch('app.utils.whatsapp_utils.generate_response')
    def test_process_whatsapp_message_generation_failure(self, mock_generate, mock_send):
        """Test message processing with response generation failure."""
        mock_generate.side_effect = Exception("Generation failed")
        
        result = process_whatsapp_message(self.sample_message)
        
        # Should handle error gracefully
        self.assertFalse(result)
        mock_send.assert_not_called()
    
    @patch('app.utils.whatsapp_utils.send_message')
    @patch('app.utils.whatsapp_utils.generate_response')
    def test_process_whatsapp_message_send_failure(self, mock_generate, mock_send):
        """Test message processing with send failure."""
        mock_generate.return_value = "Test response"
        mock_send.return_value = False
        
        result = process_whatsapp_message(self.sample_message)
        
        # Should return False on send failure
        self.assertFalse(result)
    
    def test_process_whatsapp_message_invalid_message(self):
        """Test processing of invalid message."""
        invalid_message = {"invalid": "message"}
        
        result = process_whatsapp_message(invalid_message)
        
        # Should handle invalid message gracefully
        self.assertFalse(result)


class TestWhatsAppMessageSending(unittest.TestCase):
    """Test cases for WhatsApp message sending."""
    
    def setUp(self):
        """Set up test fixtures."""
        os.environ['ACCESS_TOKEN'] = 'test_access_token'
        os.environ['PHONE_NUMBER_ID'] = '123456789'
    
    def tearDown(self):
        """Clean up test fixtures."""
        for key in ['ACCESS_TOKEN', 'PHONE_NUMBER_ID']:
            if key in os.environ:
                del os.environ[key]
    
    @patch('requests.post')
    def test_send_message_success(self, mock_post):
        """Test successful message sending."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "messaging_product": "whatsapp",
            "messages": [{
                "id": "wamid.HBgLMTYzMTU1NTEyMzQVAgA"
            }]
        }
        mock_post.return_value = mock_response
        
        # Send message
        result = send_message("16315551234", "Test message")
        
        # Verify success
        self.assertTrue(result)
        mock_post.assert_called_once()
        
        # Verify request format
        call_args = mock_post.call_args
        self.assertIn('json', call_args.kwargs)
        json_data = call_args.kwargs['json']
        self.assertEqual(json_data['to'], '16315551234')
        self.assertEqual(json_data['text']['body'], 'Test message')
    
    @patch('requests.post')
    def test_send_message_api_error(self, mock_post):
        """Test message sending with API error."""
        # Mock API error response
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "error": {
                "message": "Invalid phone number",
                "code": 100
            }
        }
        mock_post.return_value = mock_response
        
        # Send message
        result = send_message("invalid_number", "Test message")
        
        # Verify failure
        self.assertFalse(result)
    
    @patch('requests.post')
    def test_send_message_connection_error(self, mock_post):
        """Test message sending with connection error."""
        mock_post.side_effect = Exception("Connection failed")
        
        result = send_message("16315551234", "Test message")
        
        self.assertFalse(result)
    
    @patch('requests.post')
    def test_send_message_long_message_truncation(self, mock_post):
        """Test that long messages are properly truncated."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"messages": [{"id": "test_id"}]}
        mock_post.return_value = mock_response
        
        # Create very long message
        long_message = "This is a very long message. " * 100
        
        # Send message
        result = send_message("16315551234", long_message)
        
        # Verify message was sent
        self.assertTrue(result)
        
        # Check that message was truncated if needed
        call_args = mock_post.call_args
        sent_message = call_args.kwargs['json']['text']['body']
        self.assertLessEqual(len(sent_message), 4096)  # WhatsApp limit


class TestRAGIntegration(unittest.TestCase):
    """Test cases for RAG system integration with WhatsApp."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock thread management
        self.mock_shelve_data = {}
        
        def mock_shelve_getitem(key):
            return self.mock_shelve_data.get(key)
        
        def mock_shelve_setitem(key, value):
            self.mock_shelve_data[key] = value
        
        def mock_shelve_contains(key):
            return key in self.mock_shelve_data
        
        self.shelve_patcher = patch('shelve.open')
        mock_shelve = self.shelve_patcher.start()
        mock_shelf = Mock()
        mock_shelf.__getitem__.side_effect = mock_shelve_getitem
        mock_shelf.__setitem__.side_effect = mock_shelve_setitem
        mock_shelf.__contains__.side_effect = mock_shelve_contains
        mock_shelve.return_value.__enter__.return_value = mock_shelf
    
    def tearDown(self):
        """Clean up test fixtures."""
        self.shelve_patcher.stop()
    
    @patch('app.utils.whatsapp_utils.get_rag_service')
    def test_generate_response_with_rag_service(self, mock_get_rag_service):
        """Test response generation using RAG service."""
        # Mock RAG service
        mock_rag_service = Mock()
        mock_response = Mock()
        mock_response.response = "🏠 Check-in is at 3 PM! Use lockbox code 1234."
        mock_response.confidence_score = 0.9
        mock_response.sources = ["checkin_guide.pdf"]
        
        mock_rag_service.generate_response.return_value = mock_response
        mock_get_rag_service.return_value = mock_rag_service
        
        # Generate response
        result = generate_response("What time is check-in?", "16315551234")
        
        # Verify RAG service was called
        mock_rag_service.generate_response.assert_called_once()
        call_args = mock_rag_service.generate_response.call_args[0]
        self.assertEqual(call_args[0], "What time is check-in?")
        self.assertEqual(call_args[1], "16315551234")
        
        # Verify response format
        self.assertEqual(result, "🏠 Check-in is at 3 PM! Use lockbox code 1234.")
    
    @patch('app.utils.whatsapp_utils.get_rag_service')
    def test_generate_response_with_conversation_history(self, mock_get_rag_service):
        """Test response generation with conversation history."""
        # Set up existing thread
        self.mock_shelve_data["16315551234"] = "existing_thread_id"
        
        # Mock RAG service with conversation history
        mock_rag_service = Mock()
        mock_response = Mock()
        mock_response.response = "Yes, parking is available in the driveway."
        mock_rag_service.generate_response.return_value = mock_response
        mock_get_rag_service.return_value = mock_rag_service
        
        # Generate follow-up response
        result = generate_response("What about parking?", "16315551234")
        
        # Verify conversation continuity
        mock_rag_service.generate_response.assert_called_once()
        self.assertIn("parking", result.lower())
    
    @patch('app.utils.whatsapp_utils.get_rag_service')
    def test_generate_response_fallback_on_error(self, mock_get_rag_service):
        """Test fallback response when RAG service fails."""
        # Mock RAG service failure
        mock_get_rag_service.side_effect = Exception("RAG service unavailable")
        
        # Generate response (should fallback)
        result = generate_response("Test query", "16315551234")
        
        # Should return fallback response
        self.assertIn("I'm having some difficulties", result.lower())
        self.assertIn("try again", result.lower())
    
    @patch('app.utils.whatsapp_utils.get_rag_service')
    def test_generate_response_different_users(self, mock_get_rag_service):
        """Test response generation for different users."""
        mock_rag_service = Mock()
        mock_get_rag_service.return_value = mock_rag_service
        
        # Mock different responses for different users
        def mock_generate_response(query, user_id, conversation_history=None):
            mock_response = Mock()
            mock_response.response = f"Hello {user_id[-4:]}! Check-in is at 3 PM."
            return mock_response
        
        mock_rag_service.generate_response.side_effect = mock_generate_response
        
        # Generate responses for different users
        result1 = generate_response("Check-in time?", "16315551234")
        result2 = generate_response("Check-in time?", "16315555678")
        
        # Should personalize responses
        self.assertIn("1234", result1)
        self.assertIn("5678", result2)
    
    @patch('app.utils.whatsapp_utils.get_rag_service')  
    def test_generate_response_with_emojis(self, mock_get_rag_service):
        """Test that responses include appropriate emojis."""
        mock_rag_service = Mock()
        mock_get_rag_service.return_value = mock_rag_service
        
        # Test different topics
        test_cases = [
            ("What time is check-in?", "🏠"),
            ("What's the WiFi password?", "📶"),
            ("Where can I park?", "🚗"),
            ("What time is checkout?", "👋"),
            ("Can I use the kitchen?", "🍳")
        ]
        
        for query, expected_emoji in test_cases:
            mock_response = Mock()
            mock_response.response = f"{expected_emoji} Here's the information about {query.split()[-1]}."
            mock_rag_service.generate_response.return_value = mock_response
            
            result = generate_response(query, "16315551234")
            self.assertTrue(result.startswith(expected_emoji))


class TestEndToEndWhatsAppFlow(unittest.TestCase):
    """End-to-end tests for complete WhatsApp flow."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.app = create_app()
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()
        
        # Set environment variables
        os.environ.update({
            'VERIFY_TOKEN': 'test_verify_token',
            'APP_SECRET': 'test_app_secret',
            'ACCESS_TOKEN': 'test_access_token',
            'PHONE_NUMBER_ID': '123456789'
        })
    
    def tearDown(self):
        """Clean up test fixtures."""
        self.app_context.pop()
        
        # Clean up environment variables
        for key in ['VERIFY_TOKEN', 'APP_SECRET', 'ACCESS_TOKEN', 'PHONE_NUMBER_ID']:
            if key in os.environ:
                del os.environ[key]
    
    def generate_signature(self, payload):
        """Generate valid HMAC signature for webhook payload."""
        app_secret = os.environ.get('APP_SECRET')
        signature = hmac.new(
            app_secret.encode('utf-8'),
            payload.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        return f"sha256={signature}"
    
    @patch('requests.post')
    @patch('app.utils.whatsapp_utils.get_rag_service')
    def test_complete_message_flow(self, mock_get_rag_service, mock_post):
        """Test complete message flow from webhook to response."""
        # Mock RAG service
        mock_rag_service = Mock()
        mock_response = Mock()
        mock_response.response = "🏠 Check-in is at 3 PM! Use lockbox code 1234."
        mock_response.confidence_score = 0.9
        mock_rag_service.generate_response.return_value = mock_response
        mock_get_rag_service.return_value = mock_rag_service
        
        # Mock WhatsApp API send
        mock_api_response = Mock()
        mock_api_response.status_code = 200
        mock_api_response.json.return_value = {"messages": [{"id": "sent_message_id"}]}
        mock_post.return_value = mock_api_response
        
        # Create webhook payload
        webhook_data = {
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {"phone_number_id": "123456789"},
                        "messages": [{
                            "from": "16315551234",
                            "id": "test_message_id",
                            "timestamp": "1678901234",
                            "text": {"body": "What time is check-in?"},
                            "type": "text"
                        }]
                    }
                }]
            }]
        }
        
        payload = json.dumps(webhook_data)
        signature = self.generate_signature(payload)
        
        # Send webhook
        response = self.client.post(
            '/webhook',
            data=payload,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature}
        )
        
        # Verify webhook was processed successfully
        self.assertEqual(response.status_code, 200)
        
        # Verify RAG service was called
        mock_rag_service.generate_response.assert_called_once()
        
        # Verify WhatsApp message was sent
        mock_post.assert_called_once()
        sent_data = mock_post.call_args.kwargs['json']
        self.assertEqual(sent_data['to'], '16315551234')
        self.assertIn('Check-in is at 3 PM', sent_data['text']['body'])
    
    @patch('requests.post')
    @patch('app.utils.whatsapp_utils.get_rag_service')  
    def test_conversation_continuity(self, mock_get_rag_service, mock_post):
        """Test conversation continuity across multiple messages."""
        # Mock RAG service
        mock_rag_service = Mock()
        mock_get_rag_service.return_value = mock_rag_service
        
        # Mock WhatsApp API
        mock_api_response = Mock()
        mock_api_response.status_code = 200
        mock_api_response.json.return_value = {"messages": [{"id": "sent_id"}]}
        mock_post.return_value = mock_api_response
        
        # First message
        mock_response1 = Mock()
        mock_response1.response = "Check-in is at 3 PM!"
        mock_rag_service.generate_response.return_value = mock_response1
        
        webhook_data1 = {
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {"phone_number_id": "123456789"},
                        "messages": [{
                            "from": "16315551234",
                            "id": "msg1",
                            "timestamp": "1678901234",
                            "text": {"body": "What time is check-in?"},
                            "type": "text"
                        }]
                    }
                }]
            }]
        }
        
        payload1 = json.dumps(webhook_data1)
        signature1 = self.generate_signature(payload1)
        
        response1 = self.client.post(
            '/webhook',
            data=payload1,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature1}
        )
        
        self.assertEqual(response1.status_code, 200)
        
        # Second message (follow-up)
        mock_response2 = Mock()
        mock_response2.response = "WiFi password is welcome123!"
        mock_rag_service.generate_response.return_value = mock_response2
        
        webhook_data2 = {
            "object": "whatsapp_business_account", 
            "entry": [{
                "changes": [{
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {"phone_number_id": "123456789"},
                        "messages": [{
                            "from": "16315551234",
                            "id": "msg2", 
                            "timestamp": "1678901300",
                            "text": {"body": "What about WiFi?"},
                            "type": "text"
                        }]
                    }
                }]
            }]
        }
        
        payload2 = json.dumps(webhook_data2)
        signature2 = self.generate_signature(payload2)
        
        response2 = self.client.post(
            '/webhook',
            data=payload2,
            content_type='application/json',
            headers={'X-Hub-Signature-256': signature2}
        )
        
        self.assertEqual(response2.status_code, 200)
        
        # Verify both messages were processed
        self.assertEqual(mock_rag_service.generate_response.call_count, 2)


if __name__ == '__main__':
    unittest.main()