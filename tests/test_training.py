import re

import pytest

from llm_arch_cli.hardware import Hardware, hardware_symbols
from llm_arch_cli.options import OptionError
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset
from llm_arch_cli.rows import Rows
from llm_arch_cli.training import (
    TrainingOptions,
    training_rows,
    training_symbols,
)

H100X64 = Hardware("64x H100", devices=64, tflops_per_device=989.5, mfu=0.4)
PRICED = Hardware("64x H100", devices=64, tflops_per_device=989.5, mfu=0.4, price_per_hour=150)


def training(preset, hardware=None, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols
    if hardware is not None:
        symbols |= hardware_symbols(hardware)
    context = model.max_position_embeddings
    symbols |= training_symbols(TrainingOptions(**options), context, hardware)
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
        ({"tokens": 1e12, "tokens_per_param": 20}, "not --tokens and --tokens-per-param"),
        ({"flops": 1e24, "days": 3}, "not --flops and --days"),
        ({"flops": -1}, "--flops -1: must be a finite number above 0"),
        ({"days": 3}, "--days needs hardware"),
        ({"budget": 100}, "--budget needs hardware"),
        ({"tokens": 0}, "--tokens 0: must be a finite number above 0"),
        ({"tokens_per_param": -5}, "--tokens-per-param -5: must be a finite number above 0"),
        ({"tokens": float("nan")}, "--tokens nan: must be a finite"),
        ({"tokens": float("inf")}, "--tokens inf: must be a finite"),
        ({"seq_len": 0}, "--seq-len 0: must be 1 to 4096 (the model's context)"),
        ({"seq_len": 4097}, "--seq-len 4097: must be 1 to 4096 (the model's context)"),
    ],
)
def test_rejects_contradicting_or_out_of_range_options(options, message):
    with pytest.raises(OptionError, match=re.escape(message)):
        training_symbols(TrainingOptions(**options), 4096, None)


@pytest.mark.parametrize("hardware", [H100X64, Hardware("free", 1, 100, 0.5, price_per_hour=0)])
def test_a_money_budget_needs_a_price_above_zero(hardware):
    with pytest.raises(OptionError, match="--budget needs a price above 0"):
        training_symbols(TrainingOptions(budget=100), 4096, hardware)


def test_parameter_flops_are_six_per_active_parameter_per_token():
    rows, symbols = training("qwen3-30b-a3b", tokens=1e12)
    assert rows["c_param"].value == 6 * symbols["P_active"]
    assert rows["C"].value == rows["c_tok"].value * 10**12
    assert "no MTP modules" in rows["c_param"].note
    assert "MTP modules not" in training("deepseek-v3-671b")[0]["c_param"].note


def test_without_seq_len_attention_is_left_out_and_said_so():
    rows, _ = training("qwen3-8b")
    assert "c_attn" not in rows and "s" not in rows
    assert rows["c_tok"].formula == "c_param" and "give --seq-len" in rows["c_tok"].note


def test_attention_flops_follow_kaplan_for_standard_attention():
    rows, _ = training("qwen3-8b", tokens=36e12, seq_len=4096)
    assert rows["c_attn"].value == 6 * 36 * 4096 * (32 * 128)
    assert rows["c_tok"].value == rows["c_param"].value + rows["c_attn"].value
    assert rows["C"].value == rows["c_tok"].value * 36 * 10**12


def test_mla_attention_uses_query_key_and_value_head_sizes():
    rows, _ = training("deepseek-v3-671b", seq_len=4096)
    assert rows["c_attn"].value == 3 * 128 * (128 + 64 + 128) * 61 * 4096


@pytest.mark.parametrize(("seq_len", "equivalent"), [(256, 256), (512, 512), (32768, 1016)])
def test_sliding_window_layers_attend_at_most_the_window(seq_len, equivalent):
    rows, symbols = training("gemma-3-1b", tokens=1e12, seq_len=seq_len)
    assert symbols["W"] == 512
    assert rows["s_swa"].value == equivalent
    full, swa = symbols["L_full"], symbols["L_swa"]
    assert rows["c_attn"].value == 3 * 4 * 2 * 256 * (full * seq_len + swa * equivalent)


def test_time_and_cost_come_only_with_hardware():
    rows, _ = training("qwen3-8b")
    assert not {"F_eff", "t_h", "t_d", "dev_h", "cost"} & set(rows)
    rows, _ = training("qwen3-8b", H100X64)
    assert {"F_eff", "t_h", "t_d", "dev_h"} <= set(rows) and "cost" not in rows


def test_time_is_flops_over_achieved_throughput():
    rows, _ = training("qwen3-8b", PRICED, tokens=36e12, seq_len=4096)
    seconds = rows["C"].value / (64 * 989.5 * 0.4 * 10**12)
    assert rows["t_h"].value == pytest.approx(seconds / 3600)
    assert rows["t_d"].value == pytest.approx(seconds / 86400)
    assert rows["dev_h"].value == pytest.approx(seconds / 3600 * 64)
    assert rows["cost"].value == pytest.approx(seconds / 3600 * 150)
    assert "compute only" in rows["t_h"].note


def test_a_flops_budget_buys_whole_tokens_and_shows_the_optimum():
    rows, symbols = training("qwen3-8b", flops=1e24, seq_len=4096)
    assert rows["D"].value == 10**24 // rows["c_tok"].value
    assert rows["C"].value <= 10**24
    assert rows["N_opt"].value == 91_287_092_917  # floor(sqrt(1e24 / 120))
    assert rows["D_opt"].value == 20 * 91_287_092_917
    assert "R" not in rows and "D_per_N" in rows


def test_without_a_budget_there_is_no_optimum():
    rows, _ = training("qwen3-8b", tokens=1e12)
    assert "N_opt" not in rows and "C_budget" not in rows


def test_days_on_the_hardware_buy_what_its_throughput_does_in_that_time():
    rows, _ = training("qwen3-8b", H100X64, days=30, seq_len=4096)
    assert rows["t_budget"].value == 720
    assert rows["C_budget"].value == pytest.approx(720 * 3600 * 64 * 989.5 * 0.4 * 10**12)
    assert rows["t_d"].value == pytest.approx(30, rel=1e-9)


def test_money_buys_hours_at_the_price():
    rows, _ = training("qwen3-8b", PRICED, budget=108_000)
    assert rows["t_budget"].value == 720
    assert rows["cost"].value == pytest.approx(108_000, rel=1e-9)
