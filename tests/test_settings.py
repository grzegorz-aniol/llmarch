from pathlib import Path

from llm_arch_cli.settings import hardware_dir


def test_hardware_dir_prefers_the_explicit_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_ARCH_HARDWARE_DIR", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", "/elsewhere")
    assert hardware_dir() == tmp_path


def test_hardware_dir_falls_back_to_the_config_folder(monkeypatch):
    monkeypatch.delenv("LLM_ARCH_HARDWARE_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", "/cfg")
    assert hardware_dir() == Path("/cfg/llm-arch/hardware")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert hardware_dir() == Path.home() / ".config" / "llm-arch" / "hardware"
