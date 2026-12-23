"""Loading MINDS-14 audio and making the frozen development / evaluation split."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from . import config

TARGET_SR = 16_000


def load_manifest() -> pd.DataFrame:
    """One row per recording: id, locale, intent, transcript. Audio stays in the parquet."""
    frames = []
    for loc in config.LOCALES:
        d = pd.read_parquet(config.RAW_DIR / f"{loc}.parquet", columns=["path", "transcription"])
        d["locale"] = loc
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    m["intent"] = m["path"].str.split("~").str[1].str.split("/").str[0]
    m = m.rename(columns={"path": "id", "transcription": "transcript"})
    assert m["id"].is_unique, "recording ids are not unique"
    assert set(m["intent"]) == set(config.INTENTS)
    return m[["id", "locale", "intent", "transcript"]]


def make_split(manifest: pd.DataFrame, seed: int = config.SPLIT_SEED,
               dev_fraction: float = config.DEV_FRACTION) -> pd.DataFrame:
    """Stratify by intent and locale; within each stratum a seeded share goes to dev."""
    rng = np.random.default_rng(seed)
    out = manifest.copy()
    out["split"] = "eval"
    for _, idx in out.sort_values("id").groupby(["intent", "locale"]).groups.items():
        idx = np.array(sorted(idx))
        n_dev = int(round(len(idx) * dev_fraction))
        dev_idx = rng.choice(idx, size=n_dev, replace=False)
        out.loc[dev_idx, "split"] = "dev"
    return out


def decode_audio(wav_bytes: bytes) -> np.ndarray:
    """Decode a MINDS-14 WAV (8 kHz mu-law) to 16 kHz float32 mono for Whisper."""
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    return x


def iter_audio(ids: set[str] | None = None):
    """Yield (id, 16 kHz audio) for every recording, or only those in ids."""
    for loc in config.LOCALES:
        d = pd.read_parquet(config.RAW_DIR / f"{loc}.parquet", columns=["path", "audio"])
        for rid, audio in zip(d["path"], d["audio"]):
            if ids is None or rid in ids:
                yield rid, decode_audio(audio["bytes"])


def load_split() -> pd.DataFrame:
    path = config.RESULTS_DIR / "split.csv"
    return pd.read_csv(path)
