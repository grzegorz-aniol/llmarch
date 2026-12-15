"""Settings from environment variables, read only here."""

import os
from pathlib import Path


def hf_token() -> str | None:
    """Hugging Face access token for gated or private repos (`HF_TOKEN`), or None."""
    return os.environ.get("HF_TOKEN") or None


def hardware_dir() -> Path:
    """The user's hardware profiles: `LLMARCH_HARDWARE_DIR`, else the llmarch config folder."""
    if folder := os.environ.get("LLMARCH_HARDWARE_DIR"):
        return Path(folder).expanduser()
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config) / "llmarch" / "hardware"
