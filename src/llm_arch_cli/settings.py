"""Settings from environment variables, read only here."""

import os


def hf_token() -> str | None:
    """Hugging Face access token for gated or private repos (`HF_TOKEN`), or None."""
    return os.environ.get("HF_TOKEN") or None
