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


def test_main_command_prints_model_facts_and_parameters():
    result = run("--preset", "qwen3-8b")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "Qwen3 8B"
    assert "Model" in lines and "Parameters" in lines
    total = next(line for line in lines if "Total parameters" in line)
    assert total.endswith("8\u202f190\u202f735\u202f360  ≈ 8.19 B")
    assert "Notes" not in lines


def test_main_command_lists_set_changes_and_warnings_under_the_table(tmp_path):
    result = run("--hf-config", str(CONFIGS / "qwen3-8b.json"), "--set", "head_dim=64")
    assert result.exit_code == 0, result.output
    notes = result.stdout.split("\nNotes\n")[1]
    assert notes == "  warning: --set head_dim=64 replaced the config value 128\n"


def test_main_command_loads_a_model_file(tmp_path):
    out = tmp_path / "m.json"
    run("convert", "--hf-config", str(CONFIGS / "gpt-2-124m.json"), "-o", str(out))
    result = run("--arch-model", str(out))
    assert result.exit_code == 0, result.output
    assert "Position embedding" in result.stdout


def test_main_command_errors_are_one_line():
    for args, message in [
        ((), None),
        (("--preset", "qwen3-8b", "--hf-repo", "a/b"), "(got --hf-repo and --preset)"),
        (("--preset", "qwen3-8b", "--set", "x=1"), "a model from --preset is complete"),
        (("--preset", "nope"), "Unknown preset 'nope'"),
        (("--preset", "qwen3-8b", "presets"), "model options go without a command"),
    ]:
        result = run(*args)
        if message is None:
            assert "Usage" in result.output  # no arguments: the help
            continue
        assert result.exit_code == 1, args
        assert result.stderr.startswith("llm-arch: ") and message in result.stderr
        assert result.stderr.count("\n") == 1


def test_presets_lists_name_title_and_total():
    result = run("presets")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert len(lines) == 21
    assert lines[0].split() == ["command-r-35b", "Command", "R", "35B", "32.30", "B", "parameters"]


def test_json_output_has_every_row_with_its_formula():
    result = run("--preset", "deepseek-v3-671b", "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    rows = {r["id"]: r for r in data["sections"]["parameters"]}
    assert rows["P_total"]["value"] == 684_489_845_504
    assert rows["P_mtp"]["formula"].startswith("n_mtp · (")


def test_explain_shows_formulas_in_the_table():
    result = run("--preset", "qwen3-8b", "--explain")
    assert "P_total = P_emb + P_attn_all + P_mlp_all + P_norm_all + P_head" in result.stdout


def test_output_flags_go_without_a_command():
    result = run("--json", "presets")
    assert result.exit_code == 1 and "model options go without a command" in result.stderr


def test_hardware_section_from_a_profile_and_options():
    result = run("--preset", "qwen3-8b", "--hardware", "rx7900", "--devices", "2")
    assert result.exit_code == 0, result.output
    section = result.stdout.split("\nHardware\n")[1]
    assert "Devices" in section and "123 TFLOPS" in section and "40 %" in section


def test_hardware_options_without_a_profile_must_be_complete():
    result = run("--preset", "qwen3-8b", "--devices", "8")
    assert result.exit_code == 1
    assert result.stderr == (
        "llm-arch: without --hardware, give --devices, --tflops-per-device, --mfu "
        "(missing: --tflops-per-device, --mfu)\n"
    )


def test_hardware_command_lists_shipped_profiles():
    result = run("hardware")
    assert result.exit_code == 0
    assert any(line.startswith("rx7900") and "1 × 123 TFLOPS, mfu 0.4" in line
               for line in result.stdout.splitlines())  # fmt: skip


def test_training_section_appears_with_token_options_or_hardware():
    assert "\nTraining\n" not in run("--preset", "qwen3-8b").stdout
    assert "\nTraining\n" in run("--preset", "qwen3-8b", "--tokens", "36e12").stdout
    assert "\nTraining\n" in run("--preset", "qwen3-8b", "--hardware", "h100-sxm").stdout
    assert "\nTraining\n" in run("--preset", "qwen3-8b", "--seq-len", "4096").stdout


def test_contradicting_token_options_are_one_error_line():
    result = run("--preset", "qwen3-8b", "--tokens", "1e12", "--tokens-per-param", "20")
    assert result.exit_code == 1
    assert result.stderr == (
        "llm-arch: give one option that sets the training tokens, not --tokens and --tokens-per-param\n"
    )


def test_any_main_option_with_a_command_is_an_error():
    for options in (["--devices", "0"], ["--tokens", "1e12"], ["--explain"]):
        result = run(*options, "presets")
        assert result.exit_code == 1, options


def test_flops_are_shown_in_scientific_notation():
    result = run("--preset", "qwen3-8b", "--tokens", "36e12", "--seq-len", "4096")
    assert "1.9 × 10^24 FLOPs" in result.stdout


def test_training_time_and_cost_with_a_priced_profile():
    result = run("--preset", "qwen3-8b", "--tokens", "36e12", "--seq-len", "4096",
                 "--hardware", "h100-sxm", "--devices", "64", "--price-per-hour", "150")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "20\u202f831.3 h" in result.stdout and "868 days" in result.stdout
    assert "3\u202f124\u202f701.4" in result.stdout


def test_a_days_budget_on_hardware_gives_the_tokens_it_buys():
    result = run("--preset", "qwen3-8b", "--seq-len", "4096", "--hardware", "h100-sxm",
                 "--devices", "64", "--days", "30")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "1 244 278 891 445" in result.stdout and "30 days" in result.stdout


def test_a_budget_without_hardware_is_one_error_line():
    result = run("--preset", "qwen3-8b", "--days", "3")
    assert result.exit_code == 1
    assert result.stderr.startswith("llm-arch: --days needs hardware")


def test_inference_memory_section_with_context():
    assert "\nInference memory\n" not in run("--preset", "qwen3-8b").stdout
    result = run("--preset", "qwen3-8b", "--context", "32768")
    assert result.exit_code == 0, result.output
    assert "147 456 B  ≈ 144 KiB" in result.stdout


def test_inference_options_without_context_are_one_error_line():
    result = run("--preset", "qwen3-8b", "--batch", "8")
    assert result.exit_code == 1
    assert result.stderr.startswith("llm-arch: the inference estimate needs --context")


def test_training_memory_section_with_its_options():
    result = run("--preset", "qwen3-8b", "--seq-len", "4096", "--method", "full")
    assert result.exit_code == 0, result.output
    assert "\nTraining memory, one GPU\n" in result.stdout
    assert "175 605 309 440 B" in result.stdout


def test_training_memory_without_seq_len_is_one_error_line():
    result = run("--preset", "qwen3-8b", "--checkpointing")
    assert result.exit_code == 1
    assert result.stderr == "llm-arch: the training memory estimate needs --seq-len\n"


def test_a_run_that_does_not_fit_is_a_warning():
    result = run(
        "--preset", "qwen3-8b", "--seq-len", "4096", "--method", "full", "--hardware", "h100-sxm"
    )
    assert result.exit_code == 0, result.output
    assert "\nTraining memory per device\n" in result.stdout
    assert (
        "warning: the training run needs 219.5 % of each device's memory: it does not fit"
        in result.stdout
    )
    fits = run(
        "--preset",
        "qwen3-8b",
        "--seq-len",
        "4096",
        "--method",
        "full",
        "--hardware",
        "h100-sxm",
        "--devices",
        "8",
    )
    assert "does not fit" not in fits.stdout
