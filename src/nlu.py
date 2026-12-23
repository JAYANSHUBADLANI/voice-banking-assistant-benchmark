"""Intent detection and reply writing with a local LLM served by Ollama."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from . import config

INTENT_DESCRIPTIONS = {
    "ABROAD": "using a card or the account while travelling or living abroad",
    "ADDRESS": "changing the address registered on the account",
    "APP_ERROR": "a problem with the mobile app or online banking",
    "ATM_LIMIT": "the cash withdrawal limit at ATMs",
    "BALANCE": "checking how much money is in the account",
    "BUSINESS_LOAN": "applying for or asking about a loan for a business",
    "CARD_ISSUES": "a card that is lost, stolen, damaged or not working, or a new card (not a request to freeze it)",
    "CASH_DEPOSIT": "how to deposit or pay money, cash or a cheque into the account",
    "DIRECT_DEBIT": "setting up, changing or cancelling a direct debit",
    "FREEZE": "asking to freeze, block or put a hold on a card or the account, for example after losing it",
    "HIGH_VALUE_PAYMENT": "a large payment that needs extra confirmation, such as an SMS or text message code",
    "JOINT_ACCOUNT": "opening a joint account or adding someone to an account",
    "LATEST_TRANSACTIONS": "seeing recent transactions, or checking payments the caller does not recognise",
    "PAY_BILL": "paying a bill, including a credit card bill or a utility bill, or making an ordinary payment",
}

SYSTEM_PROMPT = (
    "You are the voice assistant of a retail bank, answering a phone call. "
    "Read what the caller said, decide which ONE of these intents it is, and "
    "write a short reply that will be spoken aloud.\n\nIntents:\n"
    + "\n".join(f"- {k}: {v}" for k, v in INTENT_DESCRIPTIONS.items())
    + "\n\nThe caller's words come from speech recognition and may contain "
    "mistakes; go by the most likely meaning.\n"
    'Answer with JSON only, in this order: {"intent": "<one intent name from the list>", '
    '"reply": "<one or two short spoken sentences>"}. The reply must say what the caller '
    "wants help with and the next step. No lists, no markdown, no account numbers."
)

INVALID = "INVALID"


def parse_output(raw: str) -> tuple[str, str]:
    """Parse the model's JSON into (intent, reply). Unknown or unparsable intents
    map to INVALID, which is scored as wrong."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return INVALID, ""
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return INVALID, ""
    if not isinstance(obj, dict):
        return INVALID, ""
    intent = str(obj.get("intent", "")).strip().upper().replace(" ", "_")
    reply = str(obj.get("reply", "")).strip()
    if intent not in config.INTENTS:
        intent = INVALID
    return intent, reply


_INTENT_DONE = re.compile(r'"intent"\s*:\s*"([^"]*)"')
_REPLY_START = re.compile(r'"reply"\s*:\s*"')
_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": " ", "t": " ", "r": " "}


def partial_reply(buffer: str) -> tuple[str, bool]:
    """From a partial JSON buffer, return (reply text so far, reply string closed?)."""
    m = _REPLY_START.search(buffer)
    if not m:
        return "", False
    out, i, s = [], m.end(), buffer
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            if i + 1 >= len(s):
                break
            out.append(_ESCAPES.get(s[i + 1], s[i + 1]))
            i += 2
            continue
        if ch == '"':
            return "".join(out), True
        out.append(ch)
        i += 1
    return "".join(out), False


def first_sentence(reply_so_far: str, closed: bool) -> str | None:
    """The first complete sentence of a reply being streamed, or None if not yet complete."""
    m = re.search(r"[.!?](\s)", reply_so_far)
    if m:
        return reply_so_far[: m.start() + 1].strip()
    if closed and reply_so_far.strip():
        return reply_so_far.strip()
    return None


@dataclass
class LLMResult:
    raw: str
    intent: str
    reply: str
    ttft_s: float
    first_sentence_s: float | None
    first_sentence: str | None
    total_s: float
    eval_tokens: int = 0
    prompt_tokens: int = 0
    extra: dict = field(default_factory=dict)


class OllamaNLU:
    def __init__(self, model: str, url: str = config.OLLAMA_URL, num_predict: int = 160):
        import requests

        self._requests = requests
        self.model, self.url, self.num_predict = model, url, num_predict

    def _payload(self, text: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Caller: {text}"},
            ],
            "stream": True,
            "format": "json",
            "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_predict": self.num_predict, "num_ctx": 2048},
        }

    def stream(self, text: str) -> Iterator[tuple[str, dict | None]]:
        """Yield (content chunk, final stats or None)."""
        with self._requests.post(f"{self.url}/api/chat", json=self._payload(text), stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                yield msg.get("message", {}).get("content", ""), (msg if msg.get("done") else None)

    def intent_only(self, text: str) -> tuple[str, str, float]:
        """Generate only until the intent field closes, then drop the connection.

        Decoding is greedy at temperature 0 and the prompt asks for the intent
        first, so the tokens up to that point are the same ones a full call
        produces; only the reply is skipped. Returns (intent, raw prefix, seconds).
        """
        t0 = time.perf_counter()
        buf = ""
        for chunk, final in self.stream(text):
            buf += chunk
            m = _INTENT_DONE.search(buf)
            if m:
                intent = m.group(1).strip().upper().replace(" ", "_")
                return (intent if intent in config.INTENTS else INVALID), buf, time.perf_counter() - t0
            if final is not None:
                break
        intent, _ = parse_output(buf)
        return intent, buf, time.perf_counter() - t0

    def unload(self) -> None:
        self._requests.post(f"{self.url}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=120)


class FakeNLU:
    """Streams a fixed JSON string in small chunks; used by tests."""

    intent_only = OllamaNLU.intent_only

    def __init__(self, raw: str, chunk: int = 5, delay_s: float = 0.0):
        self.raw, self.chunk, self.delay_s, self.model = raw, chunk, delay_s, "fake"

    def stream(self, text: str):
        for i in range(0, len(self.raw), self.chunk):
            time.sleep(self.delay_s)
            yield self.raw[i : i + self.chunk], None
        yield "", {"done": True, "eval_count": 0, "prompt_eval_count": 0}
