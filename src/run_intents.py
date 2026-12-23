"""Intent accuracy grid: every LLM on every text source. Resumable JSONL cache.

Usage: python -m src.run_intents dev|eval [--sources google_asr,small] [model ...]

Only the intent field is generated (see OllamaNLU.intent_only). When two sources
give the same text for a call, the model is asked once and the answer is reused,
because the prompt would be identical and decoding is greedy.
"""

import hashlib
import json
import sys

import pandas as pd

from . import config, data
from .nlu import SYSTEM_PROMPT, OllamaNLU

SOURCES = ("google_asr",) + config.WHISPER_SIZES


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]


def load_texts(split: pd.DataFrame) -> dict[str, dict[str, str]]:
    """source -> {recording id -> text}"""
    texts = {"google_asr": dict(zip(split.id, split.transcript))}
    for size in config.WHISPER_SIZES:
        rows = [json.loads(l) for l in (config.CACHE_DIR / f"stt_{size}.jsonl").open()]
        texts[size] = {r["id"]: r["text"] for r in rows}
    return texts


def main(which: str, models=config.LLMS, sources=SOURCES) -> None:
    split = data.load_split()
    ids = list(split[split.split == which].id)
    texts = load_texts(split)
    ph = prompt_hash()
    for model in models:
        path = config.CACHE_DIR / f"intent_{which}_{model.replace(':', '-')}_{ph}.jsonl"
        known, done = {}, set()
        if path.exists():
            for r in map(json.loads, path.open()):
                known[r["text"]] = r
                done.add((r["source"], r["id"]))
        nlu = OllamaNLU(model)
        nlu.intent_only("warm up")
        with path.open("a") as f:
            for source in sources:
                for i, rid in enumerate(ids):
                    if (source, rid) in done:
                        continue
                    text = texts[source][rid]
                    hit = known.get(text)
                    if hit:
                        intent, raw, secs, reused = hit["intent"], hit["raw"], None, True
                    else:
                        intent, raw, secs = nlu.intent_only(text)
                        reused = False
                    row = {"source": source, "id": rid, "text": text, "intent": intent,
                           "raw": raw, "llm_s": secs, "reused": reused}
                    known.setdefault(text, row)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if i % 200 == 0:
                        print(which, model, source, i, flush=True)
        nlu.unload()
        print(which, model, "done", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    sources = SOURCES
    if "--sources" in args:
        k = args.index("--sources")
        sources = tuple(args[k + 1].split(","))
        del args[k : k + 2]
    main(args[0], tuple(args[1:]) or config.LLMS, sources)
