import logging
from flask import current_app, jsonify
import requests

from app.services.rag_service import generate_response
import re


def log_http_response(response):
    logging.info(f"Status: {response.status_code}")
    logging.info(f"Content-type: {response.headers.get('content-type')}")
    logging.info(f"Body: {response.text}")


def get_text_message_input(recipient, text):
    return {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": recipient,
        "type": "text",
        "text": {"preview_url": False, "body": text},
    }


# def generate_response(response):
#     # Return text in uppercase
#     return response.upper()


def send_message(data):
    headers = {
        "Content-type": "application/json",
        "Authorization": f"Bearer {current_app.config['ACCESS_TOKEN']}",
    }

    url = f"https://graph.facebook.com/{current_app.config['VERSION']}/{current_app.config['PHONE_NUMBER_ID']}/messages"

    try:
        response = requests.post(
            url, json=data, headers=headers, timeout=10
        )  # 10 seconds timeout as an example
        response.raise_for_status()  # Raises an HTTPError if the HTTP request returned an unsuccessful status code
    except requests.Timeout:
        logging.error("Timeout occurred while sending message")
        return jsonify({"status": "error", "message": "Request timed out"}), 408
    except requests.HTTPError as e:
        if e.response.status_code == 400:
            error_details = e.response.json() if e.response.headers.get('content-type', '').startswith('application/json') else e.response.text
            logging.error(f"WhatsApp API 400 error: {error_details}")
            if isinstance(error_details, dict) and error_details.get('error', {}).get('code') == 10:
                logging.error("ACCESS TOKEN EXPIRED OR INSUFFICIENT PERMISSIONS: Please update your ACCESS_TOKEN in .env file")
                return jsonify({"status": "error", "message": "Access token expired or insufficient permissions"}), 401
        logging.error(f"HTTP error: {e}")
        return jsonify({"status": "error", "message": "Failed to send message"}), 500
    except (
        requests.RequestException
    ) as e:  # This will catch any general request exception
        logging.error(f"Request failed due to: {e}")
        return jsonify({"status": "error", "message": "Failed to send message"}), 500
    else:
        # Process the response as normal
        log_http_response(response)
        return response


def process_text_for_whatsapp(text):
    # Remove brackets
    pattern = r"\【.*?\】"
    # Substitute the pattern with an empty string
    text = re.sub(pattern, "", text).strip()

    # Pattern to find double asterisks including the word(s) in between
    pattern = r"\*\*(.*?)\*\*"

    # Replacement pattern with single asterisks
    replacement = r"*\1*"

    # Substitute occurrences of the pattern with the replacement
    whatsapp_style_text = re.sub(pattern, replacement, text)

    return whatsapp_style_text


def process_whatsapp_message(body):
    wa_id = body["entry"][0]["changes"][0]["value"]["contacts"][0]["wa_id"]
    name = body["entry"][0]["changes"][0]["value"]["contacts"][0]["profile"]["name"]

    message = body["entry"][0]["changes"][0]["value"]["messages"][0]
    message_body = message["text"]["body"]

    # Log incoming message for monitoring
    logging.info(f"Processing WhatsApp message from {name} ({wa_id}): {message_body[:100]}...")

    # Enhanced RAG Integration (replaces OpenAI Assistant)
    response = generate_response(message_body, wa_id, name)
    
    # Additional text processing for WhatsApp (RAG service already optimizes, but ensure compatibility)
    processed_response = process_text_for_whatsapp(response)

    # Log outgoing response
    logging.info(f"Sending response to {name}: {len(processed_response)} chars")

    data = get_text_message_input(current_app.config["RECIPIENT_WAID"], processed_response)
    send_message(data)


def is_valid_whatsapp_message(body):
    """
    Check if the incoming webhook event has a valid WhatsApp message structure.
    """
    return (
        body.get("object")
        and body.get("entry")
        and body["entry"][0].get("changes")
        and body["entry"][0]["changes"][0].get("value")
        and body["entry"][0]["changes"][0]["value"].get("messages")
        and body["entry"][0]["changes"][0]["value"]["messages"][0]
    )
