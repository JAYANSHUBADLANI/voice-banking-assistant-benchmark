"""Fixed settings for the whole study: paths, intents, models and the split seed."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# MINDS-14 on Hugging Face, pinned to one commit so the audio cannot change under me.
DATASET_REPO = "PolyAI/minds14"
DATASET_REVISION = "40ce77cb32a384e4d50a568e1ec39ac804019d33"
LOCALES = ("en-US", "en-GB", "en-AU")

INTENTS = (
    "ABROAD",
    "ADDRESS",
    "APP_ERROR",
    "ATM_LIMIT",
    "BALANCE",
    "BUSINESS_LOAN",
    "CARD_ISSUES",
    "CASH_DEPOSIT",
    "DIRECT_DEBIT",
    "FREEZE",
    "HIGH_VALUE_PAYMENT",
    "JOINT_ACCOUNT",
    "LATEST_TRANSACTIONS",
    "PAY_BILL",
)

SPLIT_SEED = 20210402
DEV_FRACTION = 0.2

WHISPER_SIZES = ("tiny", "base", "small", "medium")
WHISPER_REVISIONS = {
    "tiny": "6caf9c55601caafbe6508a8b0d216bdf4783c4e8",
    "base": "1e3e249fb8d01c655324bd6841b1deadffd6d04c",
    "small": "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
    "medium": "7fc08c4eac4c316526498f147dfdee6f6303f975",
}
LLMS = ("qwen2.5:7b", "qwen2.5:14b")
OLLAMA_URL = "http://localhost:11434"

KOKORO_MODEL = MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS_DIR / "voices-v1.0.bin"
KOKORO_VOICE = "af_heart"

# Conversational budget for end-to-end time to first audio, in seconds.
LATENCY_BUDGET_S = 2.0

# A reply passes the format check if it is non-empty, at most this many words,
# and mentions the topic of the detected intent.
REPLY_MAX_WORDS = 60
