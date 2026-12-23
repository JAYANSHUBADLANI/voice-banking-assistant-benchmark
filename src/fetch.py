"""Download the audio, the Whisper models and the Kokoro voice (about 2.7 GB in total)."""

import requests

from . import config

HF = "https://huggingface.co/datasets"
KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"


def _get(url: str, dest) -> None:
    if dest.exists():
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    part.rename(dest)
    print("got", dest.name)


def main() -> None:
    from huggingface_hub import snapshot_download

    for loc in config.LOCALES:
        _get(f"{HF}/{config.DATASET_REPO}/resolve/{config.DATASET_REVISION}/{loc}/train-00000-of-00001.parquet",
             config.RAW_DIR / f"{loc}.parquet")
    for size, rev in config.WHISPER_REVISIONS.items():
        snapshot_download(f"mlx-community/whisper-{size}-mlx", revision=rev,
                          local_dir=config.MODELS_DIR / f"whisper-{size}")
    _get(f"{KOKORO_RELEASE}/{config.KOKORO_MODEL.name}", config.KOKORO_MODEL)
    _get(f"{KOKORO_RELEASE}/{config.KOKORO_VOICES.name}", config.KOKORO_VOICES)


if __name__ == "__main__":
    main()
