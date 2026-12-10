import asyncio
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel


class AsyncRecorder:
    def __init__(self):
        self.model = WhisperModel("small", device="cpu", compute_type="int8")
        self.fs = 16000
        print("🎙️ Whisper model loaded. Ready to listen.")

    def _record_until_silence(self) -> np.ndarray | None:
        """Record audio synchronously in a worker thread until silence or max duration."""
        chunk_size = 1024
        silence_threshold = 0.01  # Adjust based on your microphone sensitivity
        max_silence_duration = 1.2  # Seconds of silence before stopping
        max_silence_chunks = int(max_silence_duration * (self.fs / chunk_size))
        max_chunks = int(25 * (self.fs / chunk_size))

        recording = []
        silent_chunks = 0
        started_talking = False

        with sd.InputStream(samplerate=self.fs, channels=1, blocksize=chunk_size) as stream:
            while True:
                data, _ = stream.read(chunk_size)
                recording.append(data.copy())

                # Simple Energy-based VAD
                amplitude = np.max(np.abs(data))
                if amplitude > silence_threshold:
                    started_talking = True
                    silent_chunks = 0
                elif started_talking:
                    silent_chunks += 1

                # Stop if silence limit reached after talking, or if recording is too long
                if (started_talking and silent_chunks > max_silence_chunks) or len(recording) > max_chunks:
                    break

        if not started_talking:
            return None

        return np.concatenate(recording).flatten()

    def _transcribe_blocking(self, audio_data: np.ndarray) -> str:
        segments, _ = self.model.transcribe(audio_data, language="en")
        return " ".join(seg.text for seg in segments).strip()

    async def listen(self, on_event=None) -> str:
        """Listens and returns transcribed text. Stops automatically after silence."""
        if on_event:
            await on_event("listening", "🎤 Listening...")

        audio_data = await asyncio.to_thread(self._record_until_silence)
        if audio_data is None:
            return ""

        if on_event:
            await on_event("transcribing", "🔍 Transcribing...")

        return await asyncio.to_thread(self._transcribe_blocking, audio_data)