import io
import json
import urllib.error
from pathlib import Path

import pytest

from llm_arch_cli import hub
from llm_arch_cli.hf import ConfigError
from llm_arch_cli.hub import HubError, explain_gap, import_repo, repo_name
from llm_arch_cli.presets import load_preset

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = "https://huggingface.co/{}/resolve/main/config.json"
API = "https://huggingface.co/api/models/{}?expand%5B%5D=safetensors"

RECORDED = {
    CONFIG.format("Qwen/Qwen3-0.6B"): FIXTURES / "hf_configs" / "qwen3-0.6b.json",
    API.format("Qwen/Qwen3-0.6B"): FIXTURES / "hub" / "qwen3-0.6b.api.json",
    CONFIG.format("Qwen/Qwen3-8B"): FIXTURES / "hf_configs" / "qwen3-8b.json",
    API.format("Qwen/Qwen3-8B"): FIXTURES / "hub" / "qwen3-8b.api.json",
    CONFIG.format("unsloth/gemma-3-4b-it"): FIXTURES / "hub" / "gemma-3-4b-it.config.json",
    API.format("unsloth/gemma-3-4b-it"): FIXTURES / "hub" / "gemma-3-4b-it.api.json",
}


def http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "error", {}, io.BytesIO())  # type: ignore[arg-type]


def fake_hub(monkeypatch, answers: dict[str, Path], status: int = 401) -> list[str]:
    """The Hub as recorded: known URLs answer from fixtures, others with an HTTP error."""
    seen: list[str] = []

    def get(url: str) -> bytes:
        seen.append(url)
        if url in answers:
            return answers[url].read_bytes()
        raise http_error(url, status)

    monkeypatch.setattr(hub, "_get", get)
    return seen


@pytest.fixture
def recorded(monkeypatch):
    return fake_hub(monkeypatch, RECORDED)


def test_imports_config_and_reference_count(recorded):
    result = import_repo("Qwen/Qwen3-8B")
    assert result.model.reference is not None
    assert result.model.reference.safetensors_params == 8_190_735_360
    assert result.data["reference"] == {
        "hf_repo": "Qwen/Qwen3-8B",
        "safetensors_params": 8_190_735_360,
        "not_parameters": 0,
    }
    assert result.warnings == [] and result.changes == []
    assert recorded == [CONFIG.format("Qwen/Qwen3-8B"), API.format("Qwen/Qwen3-8B")]


def test_a_tied_head_stored_twice_is_explained(recorded):
    reference = import_repo("https://huggingface.co/Qwen/Qwen3-0.6B/tree/main").model.reference
    assert reference is not None and reference.not_parameters == 151_936 * 1024
    assert reference.note and "tied LM head" in reference.note


def test_a_multimodal_gap_is_the_vision_part(recorded):
    result = import_repo("unsloth/gemma-3-4b-it")
    reference = result.model.reference
    assert reference is not None and reference.note and "vision encoder" in reference.note
    assert 0 < reference.not_parameters < 10**9
    assert any("only the text model" in w for w in result.warnings)


def test_set_applies_before_the_import(recorded):
    result = import_repo("Qwen/Qwen3-8B", ["num_key_value_heads=4"])
    assert result.model.num_key_value_heads == 4
    assert result.changes[0].replaced
    assert any("differs from the Hub's by" in w for w in result.warnings)
    assert result.model.reference is not None and result.model.reference.not_parameters == 0


def test_an_unknown_private_or_gated_repo_is_one_message(recorded):
    with pytest.raises(HubError, match="org/missing: not found, private or gated.*HF_TOKEN"):
        import_repo("org/missing")


def test_the_count_is_optional(monkeypatch):
    without_api = {url: path for url, path in RECORDED.items() if "api/models" not in url}
    fake_hub(monkeypatch, without_api, status=500)
    result = import_repo("Qwen/Qwen3-8B")
    assert result.model.reference is None
    assert result.warnings == ["No reference count: Qwen/Qwen3-8B: model info: HTTP 500"]


def test_a_repo_without_config_says_so(monkeypatch):
    fake_hub(monkeypatch, {}, status=404)
    with pytest.raises(HubError, match="org/name: no config.json in the repo"):
        import_repo("org/name")


def test_causal_masks_with_inv_freq_are_explained():
    pythia = load_preset("pythia-6.9b")
    assert pythia.reference is not None
    extra, note = explain_gap(pythia, pythia.reference.safetensors_params, 6_857_302_016, False)
    assert extra == pythia.reference.not_parameters
    assert note and "inv_freq" in note


def test_an_unknown_gap_is_left_to_the_caller():
    assert explain_gap(load_preset("qwen3-8b"), 10**10, 10**10 - 7, False) == (0, None)


def test_a_config_error_still_names_the_set(monkeypatch):
    config = json.loads((FIXTURES / "hf_configs" / "qwen3-8b.json").read_text())
    del config["head_dim"]
    monkeypatch.setattr(hub, "_get", lambda url: json.dumps(config).encode())
    with pytest.raises(ConfigError, match="add --set head_dim=<int>"):
        import_repo("Qwen/Qwen3-8B")


@pytest.mark.parametrize("text", ["qwen3", "-org/name", "https://example.com/a/b", "a/b c"])
def test_rejects_what_is_not_a_repo_name(text):
    with pytest.raises(HubError, match="is not a Hub repo"):
        repo_name(text)


def test_a_repo_url_gives_its_name():
    assert (
        repo_name(" https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json") == "Qwen/Qwen3-8B"
    )


def test_sends_the_token_only_when_set(monkeypatch):
    sent = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout):
        sent.append(request.get_header("Authorization"))
        return Response(b"{}")

    monkeypatch.setattr(hub.urllib.request, "urlopen", urlopen)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub._get("https://huggingface.co/x")
    monkeypatch.setenv("HF_TOKEN", "secret")
    hub._get("https://huggingface.co/x")
    assert sent == [None, "Bearer secret"]
