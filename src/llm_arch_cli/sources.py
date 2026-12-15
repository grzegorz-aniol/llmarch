"""The four model sources of the command line, each named by its option."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from llm_arch_cli.hf import import_config
from llm_arch_cli.hub import import_repo
from llm_arch_cli.model import Model, load_model
from llm_arch_cli.overrides import Change, apply_overrides
from llm_arch_cli.presets import load_preset

OPTIONS = ("--arch-model", "--hf-config", "--hf-repo", "--preset")
HF_OPTIONS = ("--hf-config", "--hf-repo")


class SourceError(ValueError):
    """The model source options are missing, combined, or do not fit the command."""


@dataclass(frozen=True, slots=True)
class Loaded:
    """A model, its model file content when imported, and what the import noticed."""

    model: Model
    data: dict[str, object] | None = None
    warnings: list[str] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)


def _read_config(path: Path) -> dict[str, object]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SourceError(f"{path}: not valid JSON: {error}") from error
    if not isinstance(config, dict):
        raise SourceError(f"{path}: config.json must be a JSON object")
    return config


def load_source(
    *,
    arch_model: Path | None = None,
    hf_config: Path | None = None,
    hf_repo: str | None = None,
    preset: str | None = None,
    sets: Sequence[str] = (),
    allowed: Sequence[str] = OPTIONS,
) -> Loaded:
    """Load the model from the one source option given.

    Raises:
        SourceError: When none or several of the `allowed` options are given, or `--set` comes
            with a source that is complete by definition.
        ValueError, LookupError, OSError, HubError: From loading that source.
    """
    given = {
        "--arch-model": arch_model,
        "--hf-config": hf_config,
        "--hf-repo": hf_repo,
        "--preset": preset,
    }
    chosen = [option for option, value in given.items() if value is not None]
    if len(chosen) != 1 or chosen[0] not in allowed:
        what = "none" if not chosen else " and ".join(chosen)
        raise SourceError(f"give exactly one of {', '.join(allowed)} (got {what})")
    if sets and chosen[0] not in HF_OPTIONS:
        raise SourceError(
            f"--set edits a Hugging Face config; a model from {chosen[0]} is complete, "
            "so edit the model file instead"
        )
    if arch_model is not None:
        return Loaded(load_model(arch_model))
    if preset is not None:
        return Loaded(load_preset(preset))
    if hf_repo is not None:
        result = import_repo(hf_repo, sets)
        return Loaded(result.model, result.data, result.warnings, result.changes)
    assert hf_config is not None
    config, changes = apply_overrides(_read_config(hf_config), sets)
    imported = import_config(config)
    return Loaded(imported.model, imported.data, imported.warnings, changes)
