"""Model files shipped with the package, named by their file name without `.json`."""

import difflib
from importlib.resources import files

from llm_arch_cli.model import Model, model_from_json

PRESETS = files("llm_arch_cli") / "data" / "presets"


class PresetError(LookupError):
    """No preset of that name."""


def preset_names() -> list[str]:
    """Names of the shipped presets, sorted."""
    return sorted(
        p.name.removesuffix(".json") for p in PRESETS.iterdir() if p.name.endswith(".json")
    )


def load_preset(name: str) -> Model:
    """Load a shipped preset by name.

    Raises:
        PresetError: When no preset has that name; the message suggests the closest names.
    """
    names = preset_names()
    if name not in names:
        close = difflib.get_close_matches(name, names, n=3, cutoff=0.4)
        hint = f"did you mean {', '.join(close)}? " if close else ""
        raise PresetError(f"Unknown preset {name!r}: {hint}`llm-arch presets` lists them all")
    return model_from_json((PRESETS / f"{name}.json").read_text(encoding="utf-8"), f"preset {name}")
