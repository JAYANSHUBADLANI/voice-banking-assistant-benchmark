"""Speech to text with Whisper through mlx-whisper on Apple silicon."""

from __future__ import annotations

import time

import numpy as np

from . import config


class WhisperSTT:
    def __init__(self, size: str):
        import mlx_whisper  # imported here so tests never need it

        self._mlx_whisper = mlx_whisper
        self.size = size
        self.path = str(config.MODELS_DIR / f"whisper-{size}")

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Return (text, seconds). Greedy decoding at temperature 0, English forced,
        no conditioning on previous windows, so the output is deterministic."""
        t0 = time.perf_counter()
        out = self._mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.path,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=None,
        )
        return out["text"].strip(), time.perf_counter() - t0


class FakeSTT:
    """Returns a fixed text per call; used by tests."""

    def __init__(self, text: str, seconds: float = 0.0):
        self.text, self.seconds = text, seconds

    def transcribe(self, audio):
        time.sleep(self.seconds)
        return self.text, self.seconds
