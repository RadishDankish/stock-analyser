#!/usr/bin/env python
"""Download the local models used by the verifier and news sentiment (one time, CPU).

    pip install torch transformers        # CPU wheels are enough
    python scripts/fetch_models.py        # ~807 MB into the Hugging Face cache

Models (configurable in configs/default.json -> verification):
- NLI:       MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli  (369 MB, MIT)
- Sentiment: ProsusAI/finbert                             (438 MB, CC BY-NC-SA 4.0, non-commercial)

Only safetensors weights and tokenizer/config files are fetched. Nothing is downloaded at
analysis time: the pipeline loads models with local_files_only=True and falls back to the
lexical heuristics if they are missing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["nli", "sentiment"], default=None)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    from core.config import get_settings

    settings = get_settings().verification
    repos = {"nli": settings.nli_model, "sentiment": settings.sentiment_model}
    for key, repo in repos.items():
        if args.only and key != args.only:
            continue
        path = snapshot_download(
            repo,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
            ignore_patterns=["*onnx*", "*.bin", "*.h5", "*.msgpack"],
        )
        print(f"{key}: {repo} -> {path}")


if __name__ == "__main__":
    main()
