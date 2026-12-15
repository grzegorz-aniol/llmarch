import pytest

from llm_arch_cli.presets import PresetError, load_preset, preset_names


def test_lists_the_shipped_presets():
    names = preset_names()
    assert len(names) == 21
    assert {"qwen3-8b", "deepseek-v3-671b", "gpt-2-124m"} <= set(names)
    assert names == sorted(names)


def test_unknown_preset_suggests_close_names():
    with pytest.raises(PresetError, match="did you mean qwen3-8b") as error:
        load_preset("qwen3-8")
    assert "llm-arch presets" in str(error.value)
