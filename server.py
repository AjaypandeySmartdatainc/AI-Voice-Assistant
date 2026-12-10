import asyncio
import uuid
import os
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.audio.listener import AsyncRecorder
from src.audio.speaker import AsyncPlayer
from src.brain.engine import AssistantEngine
from src.utils.helpers import initialize_env, ensure_dirs

app = FastAPI()

# Mount the static directory
app.mount("/static", StaticFiles(directory="static"), name="static")

initialize_env()
ensure_dirs()

recorder = AsyncRecorder()
player = AsyncPlayer()
engine = AssistantEngine()

@app.get("/")
async def index():
    html_path = os.path.join("static", "index.html")
    if not os.path.exists(html_path):
        return HTMLResponse(content="<h1>index.html not found in static folder</h1>", status_code=404)

    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # Helper to send to UI AND Print to Console
    async def emit(event: str, message: str):
        # 1. Print to Terminal Console
        print(f"[{event.upper()}] {message}") 
        # 2. Send to Web UI
        await websocket.send_json({"type": event, "message": message})

    await emit("system", "Assistant connected and ready.")

    try:
        while True:
            # 1. Listen with VAD (Updates UI with 'listening' and 'transcribing' status)
            user_text = await recorder.listen(on_event=emit)
            
            if not user_text:
                continue

            # 2. Show Final Transcription in Console and UI
            # This ensures "You: [text]" appears as soon as you stop talking
            await emit("final", f"You: {user_text}")

            response_buffer = ""
            full_response = ""

            # 3. Stream LLM response
            async for chunk in engine.generate_response(user_text):
                response_buffer += chunk
                full_response += chunk
                
                # Check for sentence boundaries to play audio quickly
                if any(punct in response_buffer for punct in [". ", "? ", "! "]):
                    sentence = response_buffer.strip()
                    # Display partial assistant response in UI and Console
                    await emit("assistant", sentence)
                    await speak_stream(sentence)
                    response_buffer = ""

            # 4. Handle any remaining text in the buffer
            if response_buffer.strip():
                await emit("assistant", response_buffer)
                await speak_stream(response_buffer)

    except Exception as e:
        await emit("error", f"Disconnected: {str(e)}")
        print(f"CRITICAL ERROR: {e}")

async def speak_stream(text: str):
    """Generates speech and plays it."""
    audio_file = f"temp/speech_{uuid.uuid4()}.mp3"
    try:
        async with engine.client.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts",
            voice="shimmer",
            input=text,
        ) as response:
            await response.stream_to_file(audio_file)
        await player.play_audio(audio_file)
    except Exception as e:
        print(f"TTS Playback Error: {e}")

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000)