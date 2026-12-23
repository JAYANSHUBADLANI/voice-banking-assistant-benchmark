"""Time each stage on 5 development recordings and project the full run."""

import json
import time

from src import config, data
from src.nlu import OllamaNLU
from src.pipeline import respond
from src.stt import WhisperSTT
from src.tts import KokoroTTS

split = data.load_split()
dev = split[split.split == "dev"].sort_values("id").head(5)
audio = dict(data.iter_audio(set(dev.id)))
out = {"stt": {}, "llm": {}}
for size in config.WHISPER_SIZES:
    stt = WhisperSTT(size)
    stt.transcribe(audio[dev.id.iloc[0]])  # load and warm up
    secs = []
    for rid in dev.id:
        text, s = stt.transcribe(audio[rid])
        secs.append(s)
        print(size, round(s, 3), text[:70])
    out["stt"][size] = sum(secs) / len(secs)
tts = KokoroTTS()
tts.synth("Warm up.")
for model in config.LLMS:
    nlu = OllamaNLU(model)
    respond("warm up", nlu, tts)
    rows = [respond(t, nlu, tts) for t in dev.transcript]
    for r in rows:
        print(model, r["intent"], round(r["llm_total_s"], 2), round(r["first_audio_stream_s"] or -1, 2), r["reply"][:70])
    out["llm"][model] = sum(r["llm_total_s"] + (r["tts_full_s"] or 0) for r in rows) / len(rows)
    nlu.unload()
n_eval, n_all = (split.split == "eval").sum(), len(split)
stt_h = sum(v * n_all for v in out["stt"].values()) / 3600
llm_h = sum(v * n_eval * (len(config.WHISPER_SIZES) + 1) for v in out["llm"].values()) / 3600
out["projected_hours"] = {"stt_all_recordings": round(stt_h, 2), "llm_tts_eval_grid": round(llm_h, 2)}
print(json.dumps(out, indent=2))
