import json
from pathlib import Path

from typer.testing import CliRunner

from llm_arch_cli.cli import app
from llm_arch_cli.model import load_model
from llm_arch_cli.presets import PRESETS

CONFIGS = Path(__file__).parent / "fixtures" / "hf_configs"
runner = CliRunner()


def run(*args: str):
    return runner.invoke(app, list(args))


def test_convert_writes_the_model_file_to_stdout():
    result = run("convert", "--hf-config", str(CONFIGS / "qwen3-8b.json"))
    assert result.exit_code == 0, result.output
    preset = json.loads((PRESETS / "qwen3-8b.json").read_text(encoding="utf-8"))
    data = json.loads(result.stdout)
    assert {k: v for k, v in data.items() if k != "name"} == {
        k: v for k, v in preset.items() if k not in {"name", "reference"}
    }
    assert result.stderr == ""


def test_convert_to_a_file_that_loads_as_a_model(tmp_path):
    out = tmp_path / "gpt2.json"
    result = run("convert", "--hf-config", str(CONFIGS / "gpt-2-124m.json"), "-o", str(out))
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert load_model(out).hidden_size == 768


def test_convert_reports_set_changes_and_warnings_on_stderr(tmp_path):
    config = json.loads((CONFIGS / "qwen3-8b.json").read_text(encoding="utf-8"))
    del config["num_key_value_heads"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**config, "model_type": "olmo2", "head_dim": 128}))
    result = run("convert", "--hf-config", str(path), "--set", "num_key_value_heads=8",
                 "--set", "head_dim=64")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["num_key_value_heads"] == 8
    assert "--set num_key_value_heads=8 filled a key the config lacks" in result.stderr
    assert "warning: --set head_dim=64 replaced the config value 128" in result.stderr


def test_convert_fails_with_the_fix_for_an_incomplete_config(tmp_path):
    config = json.loads((CONFIGS / "mistral-7b-v0.1.json").read_text(encoding="utf-8"))
    del config["num_key_value_heads"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = run("convert", "--hf-config", str(path))
    assert result.exit_code == 1
    assert result.stderr == (
        "llm-arch: config.json lacks num_key_value_heads: add --set num_key_value_heads=<int>\n"
    )


def test_convert_needs_exactly_one_hugging_face_source():
    none = run("convert")
    assert none.exit_code == 1
    assert "give exactly one of --hf-config, --hf-repo (got none)" in none.stderr
    both = run("convert", "--hf-config", "a.json", "--hf-repo", "org/name")
    assert "(got --hf-config and --hf-repo)" in both.stderr


def test_a_missing_file_is_a_one_line_error():
    result = run("convert", "--hf-config", "/nonexistent/config.json")
    assert result.exit_code == 1
    assert result.stderr.startswith("llm-arch: [Errno 2]")
    assert result.stderr.count("\n") == 1
