"""Answer one recorded call out loud.

Usage: python -m src.demo call.wav [--whisper small] [--llm qwen2.5:7b] [--out reply.wav] [--no-play]
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from . import config, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wav", type=Path)
    ap.add_argument("--whisper", default="small", choices=config.WHISPER_SIZES)
    ap.add_argument("--llm", default="qwen2.5:7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-play", action="store_true")
    a = ap.parse_args()

    from .nlu import OllamaNLU
    from .pipeline import run_turn
    from .stt import WhisperSTT
    from .tts import KokoroTTS

    audio = data.decode_audio(a.wav.read_bytes())
    stt, nlu, tts = WhisperSTT(a.whisper), OllamaNLU(a.llm), KokoroTTS()
    stt.transcribe(audio), nlu.intent_only("warm up"), tts.synth("Warm up.")  # load the models first
    r = run_turn(audio, stt, nlu, tts)
    print(f"heard:   {r['asr_text']}\nintent:  {r['intent']}\nreply:   {r['reply']}")
    if not r["reply"]:
        return
    print(f"first audio after {r['e2e_first_audio_stream_s']:.2f} s streaming, "
          f"{r['e2e_first_audio_nostream_s']:.2f} s not streaming")
    speech, sr, _ = tts.synth(r["reply"])
    with tempfile.TemporaryDirectory() as tmp:
        out = a.out or Path(tmp) / "reply.wav"
        sf.write(out, speech, sr)
        if not a.no_play:
            subprocess.run(["afplay", str(out)], check=True)


if __name__ == "__main__":
    main()
