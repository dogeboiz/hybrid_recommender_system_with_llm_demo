"""Load HF_TOKEN from .env / environment for authenticated Hub access."""
from __future__ import annotations

import os
from pathlib import Path


def load_hf_token(root: Path | None = None) -> str | None:
    root = root or Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    if not token and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in {"HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"}:
                token = v.strip().strip('"').strip("'")
                break

    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = token
        try:
            from huggingface_hub import login

            login(token=token, add_to_git_credential=False)
        except Exception:
            # Token still in env for transformers / sentence-transformers
            pass
    return token
