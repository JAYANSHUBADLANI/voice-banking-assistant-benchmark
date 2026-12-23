"""Full spoken turns, timed: audio -> Whisper -> LLM -> Kokoro. Resumable JSONL.

Usage: python -m src.run_latency [--allow-busy]

Uses 10 evaluation calls per intent. Refuses to start on battery, in Low Power
Mode or on a busy CPU, because all three change the timings.
"""

import json
import re
import subprocess
import sys
import time

import numpy as np

from . import config, data
from .nlu import OllamaNLU
from .pipeline import run_turn
from .run_intents import prompt_hash

PER_INTENT = 10
MIN_IDLE = 85.0


def latency_ids(split, per_intent: int = PER_INTENT, seed: int = config.SPLIT_SEED) -> list[str]:
    """Seeded sample of evaluation calls, the same number from every intent, shuffled."""
    rng = np.random.default_rng(seed)
    ev = split[split.split == "eval"]
    ids = []
    for intent in config.INTENTS:
        pool = sorted(ev[ev.intent == intent].id)
        ids += list(rng.choice(pool, size=per_intent, replace=False))
    rng.shuffle(ids)
    return [str(i) for i in ids]


def _sh(*cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def machine_problems() -> list[str]:
    out = []
    if "AC Power" not in _sh("pmset", "-g", "batt"):
        out.append("running on battery")
    if re.search(r"lowpowermode\s+1", _sh("pmset", "-g")):
        out.append("Low Power Mode is on")
    idle = re.findall(r"([\d.]+)% idle", _sh("top", "-l", "2", "-n", "0"))
    if idle and float(idle[-1]) < MIN_IDLE:
        out.append(f"CPU only {idle[-1]}% idle")
    return out


def main(allow_busy: bool = False) -> None:
    from .stt import WhisperSTT
    from .tts import KokoroTTS

    ids = latency_ids(data.load_split())
    audio = dict(data.iter_audio(set(ids)))
    path = config.CACHE_DIR / f"latency_{prompt_hash()}.jsonl"
    done = set()
    if path.exists():
        done = {(r["llm"], r["stt"], r["id"]) for r in map(json.loads, path.open())}
    tts = KokoroTTS()
    tts.synth("Warm up.")
    with path.open("a") as f:
        for model in config.LLMS:
            nlu = OllamaNLU(model)
            for size in config.WHISPER_SIZES:
                todo = [i for i in ids if (model, size, i) not in done]
                if not todo:
                    continue
                problems = machine_problems()
                if problems and not allow_busy:
                    sys.exit("Not timing now: " + "; ".join(problems))
                stt = WhisperSTT(size)
                run_turn(audio[ids[0]], stt, nlu, tts)  # load everything, not recorded
                for rid in todo:
                    row = run_turn(audio[rid], stt, nlu, tts)
                    row.update(id=rid, llm=model, stt=size, at=time.strftime("%Y-%m-%dT%H:%M:%S"))
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                print(model, size, "done", flush=True)
            nlu.unload()


if __name__ == "__main__":
    main("--allow-busy" in sys.argv)
