import asyncio
import sounddevice as sd
import soundfile as sf
import os
import numpy as np

class AsyncPlayer:
    def __init__(self):
        self._lock = asyncio.Lock()

    async def play_audio(self, file_path: str):
        loop = asyncio.get_running_loop()
        if not os.path.exists(file_path): return

        try:
            # The lock prevents overlapping audio playback
            async with self._lock:
                await loop.run_in_executor(None, self._play_blocking, file_path)
        finally:
            # Clean up safely
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except Exception:
                pass

    def _play_blocking(self, file_path: str):
        data, samplerate = sf.read(file_path, dtype="float32")
        if data.ndim == 1:
            data = np.expand_dims(data, axis=1)
        
        # Normalize to prevent clipping
        max_val = np.max(np.abs(data))
        if max_val > 0:
            data = data / max_val

        sd.play(data, samplerate)
        sd.wait() # This runs in a separate thread via run_in_executor