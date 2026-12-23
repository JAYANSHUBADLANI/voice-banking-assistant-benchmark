"""Text to speech. Kokoro (82M parameters, Apache-2.0) through onnxruntime on the CPU."""

from __future__ import annotations

import subprocess
import tempfile
import time

import numpy as np

from . import config


class KokoroTTS:
    name = "kokoro-v1.0"

    def __init__(self, voice: str = config.KOKORO_VOICE):
        from kokoro_onnx import Kokoro

        self._k = Kokoro(str(config.KOKORO_MODEL), str(config.KOKORO_VOICES))
        self.voice = voice

    def synth(self, text: str) -> tuple[np.ndarray, int, float]:
        t0 = time.perf_counter()
        audio, sr = self._k.create(text, voice=self.voice, speed=1.0, lang="en-us")
        return audio, sr, time.perf_counter() - t0


class SayTTS:
    """Fallback: the built-in macOS `say` command."""

    name = "macos-say"

    def synth(self, text: str):
        import soundfile as sf

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["say", "-o", f.name, "--data-format=LEI16@22050", text], check=True)
            audio, sr = sf.read(f.name, dtype="float32")
        return audio, sr, time.perf_counter() - t0


class FakeTTS:
    name = "fake"

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds

    def synth(self, text: str):
        time.sleep(self.seconds)
        return np.zeros(160, dtype=np.float32), 16000, self.seconds
