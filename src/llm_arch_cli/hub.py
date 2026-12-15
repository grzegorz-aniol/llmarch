"""Model import from a Hugging Face Hub repo: its config.json and the safetensors count.

Only metadata is fetched, never weights. The count fills the model's `reference` section, with the
known gaps between the Hub's count and ours written out instead of left as a difference.
"""

import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from llm_arch_cli.hf import import_config
from llm_arch_cli.model import HF_REPO, Model, parse_model
from llm_arch_cli.overrides import Change, apply_overrides
from llm_arch_cli.params import model_rows
from llm_arch_cli.settings import hf_token

HUB = "https://huggingface.co"
TIMEOUT_S = 30
MAX_BYTES = 10 * 2**20


class HubError(RuntimeError):
    """The Hub could not give what was asked for."""


@dataclass(frozen=True, slots=True)
class RepoImport:
    """A model imported from a Hub repo, its model file content, and what the import noticed."""

    model: Model
    data: dict[str, object]
    warnings: list[str]
    changes: list[Change]


def _get(url: str) -> bytes:
    """GET a Hub URL, with the token when one is set; HTTP errors keep their status."""
    request = urllib.request.Request(url, headers={"User-Agent": "llm-arch-cli"})
    if token := hf_token():
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise HubError(f"{url}: answer larger than {MAX_BYTES // 2**20} MiB")
    return body


def _get_json(url: str, repo: str, what: str) -> object:
    try:
        body = _get(url)
    except urllib.error.HTTPError as error:
        # The Hub answers 401 alike for missing, private and gated repos.
        if error.code in (401, 403):
            raise HubError(
                f"{repo}: not found, private or gated. Check the name; for a gated or private "
                "repo set HF_TOKEN to a token with access, or download its config.json and use "
                "--hf-config"
            ) from error
        if error.code == 404:
            raise HubError(f"{repo}: no {what} in the repo (a GGUF-only repo?)") from error
        raise HubError(f"{repo}: {what}: HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise HubError(f"cannot reach {HUB}: {getattr(error, 'reason', error)}") from error
    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise HubError(f"{repo}: {what} is not valid JSON") from error


def repo_name(text: str) -> str:
    """`org/name` from a repo name or a huggingface.co URL.

    Raises:
        HubError: When it is not a repo name.
    """
    repo = "/".join(re.sub(r"^https?://huggingface\.co/", "", text.strip()).split("/")[:2])
    if not re.fullmatch(HF_REPO, repo):
        raise HubError(f"{text!r} is not a Hub repo: give it as organisation/name")
    return repo


def safetensors_total(repo: str) -> int | None:
    """The parameter count the Hub reports for the repo's safetensors, or None if it has none."""
    info = _get_json(f"{HUB}/api/models/{repo}?expand%5B%5D=safetensors", repo, "model info")
    total = info.get("safetensors", {}).get("total") if isinstance(info, dict) else None
    return total if isinstance(total, int) and not isinstance(total, bool) and total > 0 else None


def explain_gap(model: Model, hub: int, ours: int, multimodal: bool) -> tuple[int, str | None]:
    """The part of the Hub count that is not a parameter of our model, and what it is.

    Returns (0, None) when the gap has no known cause; the caller reports it.
    """
    gap = hub - ours
    if gap == 0:
        return 0, None
    if multimodal and gap > 0:
        return (
            gap,
            "the parts of the multimodal model outside the text model (vision encoder, projector)",
        )
    if model.tie_word_embeddings and gap == model.vocab_size * model.hidden_size:
        return gap, "the tied LM head, stored a second time as its own tensor (V · d)"
    if model.mla and gap == model.num_hidden_layers * model.mla.qk_rope_head_dim:
        return gap, "a RoPE inv_freq buffer of d_rope values per layer"
    layers, masks = model.num_hidden_layers, model.max_position_embeddings**2
    if gap == layers * masks:
        return gap, "causal-mask buffers of every layer (L · P × P)"
    # GPT-NeoX also keeps inv_freq: half the rotated part of a head, at most head_dim / 2.
    per_layer, rest = divmod(gap, layers)
    if not rest and model.head_dim and 0 < per_layer - masks <= model.head_dim // 2:
        return gap, "causal-mask buffers (P × P) and RoPE inv_freq buffers of every layer"
    return 0, None


def import_repo(text: str, assignments: Sequence[str] = ()) -> RepoImport:
    """Import a Hub repo: config.json with `--set` applied, and the Hub count as reference.

    Raises:
        HubError: When the repo or its config cannot be fetched.
        OverrideError, ConfigError, ModelError: As for a config.json on disk.
    """
    repo = repo_name(text)
    config = _get_json(f"{HUB}/{repo}/resolve/main/config.json", repo, "config.json")
    if not isinstance(config, dict):
        raise HubError(f"{repo}: config.json is not a JSON object")
    config, changes = apply_overrides(config, assignments)
    imported = import_config(config, repo)
    warnings = list(imported.warnings)
    data = dict(imported.data)
    try:
        hub = safetensors_total(repo)
    except HubError as error:
        hub = None
        warnings.append(f"No reference count: {error}")
    if hub is None:
        return RepoImport(imported.model, data, warnings, changes)
    rows = model_rows(imported.model).parameters
    ours = next(r.value for r in rows if r.id == "P_total")
    extra, note = explain_gap(imported.model, hub, ours, imported.multimodal)
    if hub - ours != extra:
        warnings.append(
            f"Our count differs from the Hub's by {hub - ours} parameters: check the fields."
        )
    reference: dict[str, object] = {
        "hf_repo": repo,
        "safetensors_params": hub,
        "not_parameters": extra,
    }
    if note:
        reference["note"] = note
    data["reference"] = reference
    return RepoImport(parse_model(data, f"imported {repo}"), data, warnings, changes)
