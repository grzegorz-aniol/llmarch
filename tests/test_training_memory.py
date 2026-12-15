import re

import pytest

from llm_arch_cli.hardware import Hardware, hardware_symbols
from llm_arch_cli.options import OptionError
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset
from llm_arch_cli.rows import Rows
from llm_arch_cli.training_memory import per_device_rows, training_memory_rows
from llm_arch_cli.training_memory_options import (
    TrainingMemoryOptions,
    resolve_choices,
    training_memory_symbols,
)


def memory(preset, seq_len, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols | {"s": seq_len}
    opts = TrainingMemoryOptions(**options)
    choices = resolve_choices(opts)
    symbols |= training_memory_symbols(opts, choices, seq_len_given=True, hardware_given=False)
    return {r.id: r for r in training_memory_rows(Rows(symbols), model, choices)}


# The web calculator's results for the same scenarios (js/engine.js `training`, Node).
WEB = [
    ("qwen3-8b", 4096, {"method": "full"}, 8_190_735_360, 175_605_309_440, 22_366_126_080),
    ("llama-3.1-8b", 4096, {"method": "lora", "lora_rank": 16}, 41_943_040, 48_414_807_654.4,
     22_028_484_608),
    ("deepseek-v3-671b", 2048, {"method": "qlora", "checkpointing": True}, 6_694_630_400,
     507_619_470_426.112, 2_792_620_032),
    ("lfm2-8b-a1b", 1024, {"method": "full", "precision": "bf16_master", "optimizer": "adamw8",
     "attention": "eager", "loss": "fused", "micro_batch": 2, "checkpointing": True},
     8_339_929_856, 92_334_688_512, 541_327_360),
    ("gemma-2-9b", 2048, {"method": "lora", "lora_targets": "attention", "optimizer": "lion"},
     17_891_328, 42_230_843_494.4, 14_450_688_000),
]  # fmt: skip


@pytest.mark.parametrize(("preset", "seq_len", "options", "trainable", "total", "activations"), WEB)
def test_matches_the_web_calculator(preset, seq_len, options, trainable, total, activations):
    rows = memory(preset, seq_len, **options)
    assert rows["P_train"].value == trainable
    assert rows["M_train"].value == pytest.approx(total, rel=1e-12)
    assert rows["A_layers"].value == activations


def test_lora_on_llama_matches_peft():
    # PEFT reports 41 943 040 trainable parameters for r = 16 on all linear layers.
    assert memory("llama-3.1-8b", 1024, method="lora")["P_train"].value == 41_943_040


def test_qlora_stores_linear_weights_in_about_4_127_bits():
    rows = memory("llama-3.1-8b", 1024, method="qlora")
    linear = rows["P_lin"].value
    total = model_rows(load_preset("llama-3.1-8b")).value("P_total")
    assert rows["M_w"].value == pytest.approx(linear * 4.127 / 8 + (total - linear) * 2)


def test_checkpointing_cuts_activations():
    off = memory("qwen3-8b", 4096)["A_layers"].value
    on = memory("qwen3-8b", 4096, checkpointing=True)["A_layers"].value
    assert on < off / 5


def test_defaults_are_named_in_the_rules_and_notes():
    rows = memory("qwen3-8b", 4096, optimizer="lion")
    assert rows["method"].rule == "--method, default"
    assert rows["optimizer"].rule == "--optimizer"
    assert rows["b"].note == "--micro-batch, default" and rows["ovh"].value == 10


def test_only_existing_parts_are_listed():
    full = memory("qwen3-8b", 4096)
    assert "M_master" not in full and "M_adapter" not in full and "A_moe" not in full
    lora = memory("qwen3-8b", 4096, method="lora")
    assert "M_g" not in lora and "M_opt" not in lora and lora["M_adapter"].value > 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "dora"}, "--method dora: must be one of full, lora, qlora"),
        ({"lora_rank": 8}, "--lora-rank and --lora-targets need --method lora or qlora"),
        ({"method": "lora", "double_quant": False}, "--double-quant needs --method qlora"),
        ({"method": "qlora", "precision": "fp32"}, "--precision applies to --method full"),
        ({"optimizer": "adam"}, "--optimizer adam: must be one of adamw, adamw8, lion, sgdm, sgd"),
    ],
)
def test_rejects_unknown_or_unused_choices(options, message):
    with pytest.raises(OptionError, match=re.escape(message)):
        resolve_choices(TrainingMemoryOptions(**options))


@pytest.mark.parametrize(
    ("options", "seq_len_given", "message"),
    [
        ({}, False, "the training memory estimate needs --seq-len"),
        ({"micro_batch": 0}, True, "--micro-batch 0: must be 1 to 1000000"),
        ({"overhead": 101}, True, "--overhead 101: must be 0 to 100 (percent)"),
        ({"method": "lora", "lora_rank": 0}, True, "--lora-rank 0: must be 1 to 65536"),
    ],
)
def test_rejects_missing_or_out_of_range_numbers(options, seq_len_given, message):
    opts = TrainingMemoryOptions(**options)
    with pytest.raises(OptionError, match=re.escape(message)):
        training_memory_symbols(opts, resolve_choices(opts), seq_len_given, hardware_given=False)


H100 = Hardware("H100", devices=8, tflops_per_device=989.5, mfu=0.4, memory_gb_per_device=80)


def per_device(preset, hardware=H100, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols | {"s": 4096} | hardware_symbols(hardware)
    opts = TrainingMemoryOptions(**options)
    choices = resolve_choices(opts)
    symbols |= training_memory_symbols(opts, choices, seq_len_given=True, hardware_given=True)
    training_memory_rows(Rows(symbols), model, choices)
    return {r.id: r for r in per_device_rows(Rows(symbols), choices)}, symbols


@pytest.mark.parametrize(
    ("sharding", "formula"),
    [
        ("zero3", "(M_w + M_g + M_opt) / n_dev"),
        ("zero2", "M_w + (M_g + M_opt) / n_dev"),
        ("zero1", "M_w + M_g + M_opt / n_dev"),
        ("none", "M_w + M_g + M_opt"),
    ],
)
def test_sharding_splits_the_model_states_across_devices(sharding, formula):
    rows, _ = per_device("qwen3-8b", sharding=sharding)
    assert rows["M_states_dev"].formula == formula
    assert rows["M_act_dev"].formula == "A_layers + A_logits"


def test_default_sharding_is_zero3_and_fits_eight_h100s():
    rows, symbols = per_device("qwen3-8b")
    assert rows["sharding"].rule == "--sharding, default"
    states = symbols["M_w"] + symbols["M_g"] + symbols["M_opt"]
    assert rows["M_states_dev"].value == states / 8
    assert rows["fit"].value == pytest.approx(rows["M_dev"].value / 80e9 * 100)
    assert rows["fits"].text == "yes"


def test_one_device_does_not_fit_and_says_so():
    one = Hardware("H100", devices=1, tflops_per_device=989.5, mfu=0.4, memory_gb_per_device=80)
    rows, _ = per_device("qwen3-8b", hardware=one)
    assert rows["fit"].value > 100 and rows["fits"].text.startswith("no")


def test_without_device_memory_there_is_no_fit_check():
    bare = Hardware("x", devices=2, tflops_per_device=100, mfu=0.4)
    rows, _ = per_device("qwen3-8b", hardware=bare)
    assert "fit" not in rows and "M_dev" in rows


def test_lora_adapters_are_split_only_with_zero3():
    rows, _ = per_device("qwen3-8b", method="lora", sharding="zero1")
    assert rows["M_states_dev"].formula == "M_w + M_adapter"
    assert "only with zero3" in rows["M_states_dev"].note


def test_sharding_needs_hardware():
    opts = TrainingMemoryOptions(sharding="zero2")
    with pytest.raises(OptionError, match="--sharding needs hardware"):
        training_memory_symbols(
            opts, resolve_choices(opts), seq_len_given=True, hardware_given=False
        )
