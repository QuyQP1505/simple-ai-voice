import os
import json
import logging
import uvicorn
import google.generativeai as genai
from fastapi.responses import Response
from twilio.twiml.voice_response import VoiceResponse, Connect, ConversationRelay, VoiceResponse
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from app.settings import settings
from app.constants import SYSTEM_PROMPT, WELCOME_GREETING


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('voice_assistant.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Configuration ---
PORT = settings.PORT
HOST = settings.HOST
GOOGLE_API_KEY = settings.GEMINI_API_KEY
GEMINI_MODEL_NAME = settings.GEMINI_MODEL_NAME
TTS_PROVIDER = settings.TTS_PROVIDER
VOICE_ID = settings.VOICE_ID

if not HOST:
    raise ValueError("NGROK_URL environment variable not set.")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable not set.")

# Configure the Gemini model
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel(
    model_name=GEMINI_MODEL_NAME,
    system_instruction=SYSTEM_PROMPT
)

# Store active chat sessions
sessions = {}

# Create FastAPI app
app = FastAPI()

async def gemini_response(chat_session, user_prompt):
    """Get a response from the Gemini API and stream it."""
    try:
        response = await chat_session.send_message_async(user_prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error getting Gemini response: {str(e)}")
        raise


@app.post("/incoming-call")
async def twiml_endpoint():
    """Endpoint that returns TwiML for Twilio to connect to the WebSocket"""
    logger.info("TwiML endpoint called")
    response = VoiceResponse()
    connect = Connect()

    conversationrelay = ConversationRelay(
        url=f'wss://{HOST}/ws',
        welcome_greeting=WELCOME_GREETING,
        tts_provider=TTS_PROVIDER,
        voice=VOICE_ID,
    )
    connect.append(conversationrelay)
    response.append(connect)
    
    return Response(content=str(response), media_type="text/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time communication"""
    await websocket.accept()
    logger.info("WebSocket connection accepted")
    call_sid = None
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message["type"] == "setup":
                call_sid = message["callSid"]
                logger.info(f"Setup for call: {call_sid}")

                # Start a new chat session for this call
                sessions[call_sid] = model.start_chat(history=[])
                logger.debug(f"Created new chat session for call: {call_sid}")
                
            elif message["type"] == "prompt":
                if not call_sid or call_sid not in sessions:
                    logger.error(f"Received prompt for unknown call_sid: {call_sid}")
                    continue

                user_prompt = message["voicePrompt"]
                logger.info(f"Processing prompt for call {call_sid}: {user_prompt}")
                
                chat_session = sessions[call_sid]
                response_text = await gemini_response(chat_session, user_prompt)
                
                # Send the complete response back to Twilio
                await websocket.send_text(
                    json.dumps({
                        "type": "text",
                        "token": response_text,
                        "last": True
                    })
                )
                logger.info(f"Sent response for call {call_sid}: {response_text}")
                
            elif message["type"] == "interrupt":
                logger.warning(f"Handling interruption for call {call_sid}")
                
            else:
                logger.warning(f"Unknown message type received: {message['type']}")
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket connection closed for call {call_sid}")
        if call_sid in sessions:
            sessions.pop(call_sid)
            logger.info(f"Cleared session for call {call_sid}")
    except Exception as e:
        logger.error(f"Unexpected error in WebSocket for call {call_sid}: {str(e)}", exc_info=True)
        if call_sid in sessions:
            sessions.pop(call_sid)

if __name__ == "__main__":
    logger.info(f"Starting server on port {PORT}")
    logger.info(f"WebSocket URL for Twilio: wss://{HOST}/ws")
    uvicorn.run(app, host="0.0.0.0", port=PORT)