import asyncio
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

class AsyncRecorder:
    def __init__(self):
        self.model = WhisperModel("small", device="cpu", compute_type="int8")
        self.fs = 16000
        print("🎙️ Whisper model loaded. Ready to listen.")

    async def listen(self, on_event=None) -> str:
        """Listens and returns transcribed text. Stops automatically after silence."""
        chunk_size = 1024
        silence_threshold = 0.01  # Adjust based on your microphone sensitivity
        max_silence_duration = 1.2  # Seconds of silence before stopping
        max_silence_chunks = int(max_silence_duration * (self.fs / chunk_size))
        
        if on_event:
            await on_event("listening", "🎤 Listening...")

        recording = []
        silent_chunks = 0
        started_talking = False

        # Open stream to monitor audio levels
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
                
                # Stop if silence limit reached after talking, or if recording is too long (30s)
                if (started_talking and silent_chunks > max_silence_chunks) or len(recording) > 400:
                    break
                
                await asyncio.sleep(0) # Yield control

        if on_event:
            await on_event("transcribing", "🔍 Transcribing...")

        audio_data = np.concatenate(recording).flatten()
        segments, _ = self.model.transcribe(audio_data, language="en")
        
        text = " ".join(seg.text for seg in segments).strip()
        return text