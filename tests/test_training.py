import pytest

from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset
from llm_arch_cli.rows import Rows
from llm_arch_cli.training import (
    TrainingError,
    TrainingOptions,
    training_rows,
    training_symbols,
)


def training(preset, hardware=None, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols | (hardware or {})
    symbols.update(training_symbols(TrainingOptions(**options), model.max_position_embeddings))
    return {r.id: r for r in training_rows(Rows(symbols), model)}, symbols


def test_default_tokens_are_chinchilla_twenty_per_active_parameter():
    rows, symbols = training("qwen3-8b")
    assert rows["R"].value == 20 and "Hoffmann" in rows["R"].note
    assert rows["D"].value == 20 * symbols["P_active"] == 163_814_707_200
    assert "D_per_N" not in rows and "D_per_N_all" not in rows


def test_ratio_option_replaces_the_default():
    rows, symbols = training("qwen3-8b", tokens_per_param=100)
    assert rows["R"].formula == "R_set" and rows["R"].note == "--tokens-per-param"
    assert rows["D"].value == 100 * symbols["P_active"]


def test_given_tokens_show_the_ratio_they_imply():
    rows, _ = training("deepseek-v3-671b", tokens=14.8e12)
    assert rows["D"].value == 14_800_000_000_000 and isinstance(rows["D"].value, int)
    assert "R" not in rows
    assert rows["D_per_N"].value == pytest.approx(394.117, abs=1e-3)
    assert rows["D_per_N_all"].value == pytest.approx(21.622, abs=1e-3)


def test_moe_uses_active_parameters_and_also_shows_all():
    rows, symbols = training("qwen3-30b-a3b")
    assert rows["D"].value == 20 * symbols["P_active"]
    assert rows["D_per_N_all"].formula == "D / P_total"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"tokens": 1e12, "tokens_per_param": 20}, "give --tokens or --tokens-per-param, not both"),
        ({"tokens": 0}, "--tokens 0: must be a finite number above 0"),
        ({"tokens_per_param": -5}, "--tokens-per-param -5: must be a finite number above 0"),
        ({"tokens": float("nan")}, "--tokens nan: must be a finite"),
        ({"tokens": float("inf")}, "--tokens inf: must be a finite"),
        ({"seq_len": 0}, "--seq-len 0: must be 1 to the model's context, 4096"),
        ({"seq_len": 4097}, "--seq-len 4097: must be 1 to the model's context, 4096"),
    ],
)
def test_rejects_contradicting_or_out_of_range_options(options, message):
    with pytest.raises(TrainingError, match=message):
        training_symbols(TrainingOptions(**options), 4096)


def test_parameter_flops_are_six_per_active_parameter_per_token():
    rows, symbols = training("qwen3-30b-a3b", tokens=1e12)
    assert rows["C_param"].value == 6 * symbols["P_active"] * 10**12
    assert "no MTP modules" in rows["C_param"].note
    assert "MTP modules not" in training("deepseek-v3-671b")[0]["C_param"].note


def test_without_seq_len_attention_is_left_out_and_said_so():
    rows, _ = training("qwen3-8b")
    assert "C_attn" not in rows and "s" not in rows
    assert rows["C"].formula == "C_param" and "give --seq-len" in rows["C"].note


def test_attention_flops_follow_kaplan_for_standard_attention():
    rows, symbols = training("qwen3-8b", tokens=36e12, seq_len=4096)
    assert rows["C_attn"].value == 6 * 36 * 4096 * (32 * 128) * 36 * 10**12
    assert rows["C"].value == rows["C_param"].value + rows["C_attn"].value


def test_mla_attention_uses_query_key_and_value_head_sizes():
    rows, _ = training("deepseek-v3-671b", tokens=1e12, seq_len=4096)
    assert rows["C_attn"].value == 3 * 128 * (128 + 64 + 128) * 61 * 4096 * 10**12


@pytest.mark.parametrize(("seq_len", "equivalent"), [(256, 256), (512, 512), (32768, 1016)])
def test_sliding_window_layers_attend_at_most_the_window(seq_len, equivalent):
    rows, symbols = training("gemma-3-1b", tokens=1e12, seq_len=seq_len)
    assert symbols["W"] == 512
    assert rows["s_swa"].value == equivalent
    full, swa = symbols["L_full"], symbols["L_swa"]
    expected = 3 * 4 * 2 * 256 * (full * seq_len + swa * equivalent) * 10**12
    assert rows["C_attn"].value == expected


H100X64 = {"n_dev": 64, "F_dev": 989.5, "mfu": 0.4}


def test_time_and_cost_come_only_with_hardware():
    rows, _ = training("qwen3-8b")
    assert not {"F_eff", "t_h", "t_d", "dev_h", "cost"} & set(rows)
    rows, _ = training("qwen3-8b", H100X64)
    assert {"F_eff", "t_h", "t_d", "dev_h"} <= set(rows) and "cost" not in rows


def test_time_is_flops_over_achieved_throughput():
    rows, _ = training("qwen3-8b", H100X64 | {"price": 150}, tokens=36e12, seq_len=4096)
    seconds = rows["C"].value / (64 * 989.5 * 0.4 * 10**12)
    assert rows["t_h"].value == pytest.approx(seconds / 3600)
    assert rows["t_d"].value == pytest.approx(seconds / 86400)
    assert rows["dev_h"].value == pytest.approx(seconds / 3600 * 64)
    assert rows["cost"].value == pytest.approx(seconds / 3600 * 150)
    assert "compute only" in rows["t_h"].note
