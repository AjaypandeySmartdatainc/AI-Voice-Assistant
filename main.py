import asyncio
from src.audio.listener import AsyncRecorder
from src.audio.speaker import AsyncPlayer, speak_text
from src.brain.engine import AssistantEngine
from src.utils.helpers import initialize_env, ensure_dirs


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
            await speak_text(engine.client, player, response_buffer)
            response_buffer = ""

    if response_buffer.strip():
        await speak_text(engine.client, player, response_buffer)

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

            normalized = user_input.strip().rstrip(".!?").lower()
            if normalized in {"exit", "quit", "stop"}:
                break

    except KeyboardInterrupt:
        print("\nAssistant shutting down safely...")


if __name__ == "__main__":
    asyncio.run(main())
