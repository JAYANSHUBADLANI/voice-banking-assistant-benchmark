"""Transcribe every recording with every Whisper size; resumable JSONL cache."""

import json
import sys

import requests

from . import config, data
from .stt import WhisperSTT


def main(sizes=config.WHISPER_SIZES):
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:  # free the GPU: no LLM resident while Whisper is timed
        for m in config.LLMS:
            requests.post(f"{config.OLLAMA_URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=60)
    except requests.RequestException:
        pass
    split = data.load_split()
    audio = dict(data.iter_audio())
    for size in sizes:
        path = config.CACHE_DIR / f"stt_{size}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["id"] for l in path.read_text().splitlines() if l.strip()}
        stt = WhisperSTT(size)
        stt.transcribe(audio[split.id.iloc[0]])  # warm-up, not recorded
        with path.open("a") as f:
            for i, rid in enumerate(split.id):
                if rid in done:
                    continue
                text, secs = stt.transcribe(audio[rid])
                f.write(json.dumps({"id": rid, "text": text, "stt_s": secs, "audio_s": len(audio[rid]) / data.TARGET_SR}) + "\n")
                if i % 200 == 0:
                    f.flush()
                    print(size, i, flush=True)
        print(size, "done", flush=True)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or config.WHISPER_SIZES)
