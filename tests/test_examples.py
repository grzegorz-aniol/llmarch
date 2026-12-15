from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_arch_cli.cli import app

EXAMPLES = Path(__file__).parent.parent / "examples"
runner = CliRunner()


MODELS = {
    "tiny-model.json": "16\u202f060\u202f672",
    "dense-sliding-window.json": "3\u202f221\u202f407\u202f744",
    "moe-model.json": "10\u202f465\u202f288\u202f192",
}
CONFIG = "config-missing-kv-heads.json"
HARDWARE = "hardware-8xh100.json"


@pytest.mark.parametrize(("file", "total"), MODELS.items())
def test_model_examples_run(file, total):
    result = runner.invoke(app, ["--arch-model", str(EXAMPLES / file)])
    assert result.exit_code == 0, result.output
    assert "Total parameters" in result.stdout and total in result.stdout


def test_incomplete_config_example_needs_set():
    config = str(EXAMPLES / CONFIG)
    failed = runner.invoke(app, ["--hf-config", config])
    assert failed.exit_code == 1
    assert "add --set num_key_value_heads=<int>" in failed.stderr
    fixed = runner.invoke(app, ["--hf-config", config, "--set", "num_key_value_heads=8"])
    assert fixed.exit_code == 0, fixed.output
    assert "7 241 732 096" in fixed.stdout


def test_every_example_is_tested():
    assert {p.name for p in EXAMPLES.iterdir()} == {*MODELS, CONFIG, HARDWARE}


def test_hardware_example_runs():
    profile = str(EXAMPLES / HARDWARE)
    result = runner.invoke(
        app, ["--arch-model", str(EXAMPLES / "tiny-model.json"), "--hardware", profile]
    )
    assert result.exit_code == 0, result.output
    assert "8x H100 SXM, rented" in result.stdout and "20 per hour" in result.stdout
