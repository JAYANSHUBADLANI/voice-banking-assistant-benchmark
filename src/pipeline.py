"""One caller turn: text (from STT or a transcript) through the LLM and TTS, timed.

Streaming and non-streaming are measured from the same LLM call. In streaming
mode the first sentence goes to TTS the moment it is complete, while the LLM
keeps generating; first audio is ready when that synthesis finishes. In
non-streaming mode the whole reply is synthesised after the LLM is done.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .nlu import first_sentence, parse_output, partial_reply


def respond(text: str, nlu, tts) -> dict:
    pool = ThreadPoolExecutor(max_workers=1)
    t0 = time.perf_counter()
    buf, ttft, fs_t, fs_text, fut, stats = "", None, None, None, None, {}

    def _synth_first(sentence: str):
        audio, sr, _ = tts.synth(sentence)
        return time.perf_counter() - t0, len(audio) / sr

    for chunk, final in nlu.stream(text):
        if chunk:
            if ttft is None:
                ttft = time.perf_counter() - t0
            buf += chunk
            if fs_text is None:
                so_far, closed = partial_reply(buf)
                s = first_sentence(so_far, closed)
                if s:
                    fs_t, fs_text = time.perf_counter() - t0, s
                    fut = pool.submit(_synth_first, s)
        if final is not None:
            stats = final
    llm_total = time.perf_counter() - t0
    intent, reply = parse_output(buf)

    stream_first_audio = None
    if fut is not None:
        stream_first_audio, _ = fut.result()
    pool.shutdown()

    tts_full_s, reply_audio_s = None, None
    if reply:
        audio, sr, tts_full_s = tts.synth(reply)
        reply_audio_s = len(audio) / sr

    return {
        "raw": buf,
        "intent": intent,
        "reply": reply,
        "llm_ttft_s": ttft,
        "llm_first_sentence_s": fs_t,
        "llm_total_s": llm_total,
        "tts_first_sentence_s": (stream_first_audio - fs_t) if stream_first_audio is not None else None,
        "tts_full_s": tts_full_s,
        "reply_audio_s": reply_audio_s,
        "first_audio_stream_s": stream_first_audio,
        "first_audio_nostream_s": (llm_total + tts_full_s) if tts_full_s is not None else None,
        "eval_tokens": stats.get("eval_count", 0),
        "prompt_tokens": stats.get("prompt_eval_count", 0),
    }


def run_turn(audio, stt, nlu, tts) -> dict:
    """Full caller turn from audio. End-to-end times add the STT time."""
    text, stt_s = stt.transcribe(audio)
    out = respond(text, nlu, tts)
    out["asr_text"], out["stt_s"] = text, stt_s
    for k in ("first_audio_stream_s", "first_audio_nostream_s"):
        out[f"e2e_{k}"] = None if out[k] is None else stt_s + out[k]
    return out
