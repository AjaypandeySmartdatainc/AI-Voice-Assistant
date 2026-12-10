import asyncio
from src.audio.listener import AsyncRecorder
from src.audio.speaker import AsyncPlayer
from src.brain.engine import AssistantEngine
from src.utils.helpers import initialize_env, ensure_dirs


async def speak(engine, player, text: str):
    """Convert text to speech and play it asynchronously."""
    audio_file = "temp/speech.mp3"

    async with engine.client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="shimmer",
        input=text,
    ) as response:
        await response.stream_to_file(audio_file)

    await player.play_audio(audio_file)


# --------------------------------------------------
# 🔹 SINGLE INTERACTION (used by UI / Streamlit)
# --------------------------------------------------
async def run_once(recorder, player, engine, on_transcription=None):

    """
    Listens once, generates response, speaks it.
    Returns user input and full assistant response.
    """

    user_input = await recorder.listen(on_event=on_transcription)

    if not user_input:
        return None, None

    response_buffer = ""
    final_response = ""

    async for chunk in engine.generate_response(user_input):
        response_buffer += chunk
        final_response += chunk

        if response_buffer.endswith((".", "?", "!")):
            await speak(engine, player, response_buffer)
            response_buffer = ""

    if response_buffer.strip():
        await speak(engine, player, response_buffer)

    return user_input, final_response


# --------------------------------------------------
# 🔹 TERMINAL MODE (original behavior)
# --------------------------------------------------
async def main():
    initialize_env()
    ensure_dirs()

    recorder = AsyncRecorder()
    player = AsyncPlayer()
    engine = AssistantEngine()

    print("🎙 Assistant is online. Say 'exit' to stop.")

    try:
        while True:
            user_input, response = await run_once(recorder, player, engine)

            if not user_input:
                continue

            print(f"You: {user_input}")
            print(f"Assistant: {response}")

            if user_input.lower() in {"exit", "quit", "stop"}:
                break

    except KeyboardInterrupt:
        print("\nAssistant shutting down safely...")


if __name__ == "__main__":
    asyncio.run(main())
