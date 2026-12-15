from pathlib import Path

import pytest

from llm_arch_cli.sources import SourceError, load_source

CONFIGS = Path(__file__).parent / "fixtures" / "hf_configs"


def test_loads_a_preset_without_import_details():
    loaded = load_source(preset="qwen3-8b")
    assert loaded.model.hidden_size == 4096
    assert loaded.data is None and loaded.warnings == [] and loaded.changes == []


def test_set_is_rejected_for_complete_sources(tmp_path):
    with pytest.raises(SourceError, match="a model from --preset is complete"):
        load_source(preset="qwen3-8b", sets=["head_dim=64"])
    with pytest.raises(SourceError, match="a model from --arch-model is complete"):
        load_source(arch_model=tmp_path / "m.json", sets=["head_dim=64"])


def test_exactly_one_source():
    with pytest.raises(
        SourceError,
        match=r"give exactly one of --arch-model, --hf-config, --hf-repo, --preset \(got none\)",
    ):
        load_source()
    with pytest.raises(SourceError, match=r"\(got --hf-config and --preset\)"):
        load_source(hf_config=CONFIGS / "qwen3-8b.json", preset="qwen3-8b")


def test_a_config_that_is_not_an_object(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1]")
    with pytest.raises(SourceError, match="config.json must be a JSON object"):
        load_source(hf_config=path)
