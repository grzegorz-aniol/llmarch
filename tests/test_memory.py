import re

import pytest

from llm_arch_cli.memory import InferenceOptions, inference_rows, inference_symbols
from llm_arch_cli.options import OptionError
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset
from llm_arch_cli.rows import Rows


def inference(preset, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols
    symbols |= inference_symbols(InferenceOptions(**options), model.max_position_embeddings)
    return {r.id: r for r in inference_rows(Rows(symbols), model)}, symbols


def test_qwen3_8b_kv_cache_per_token_matches_the_reference():
    rows, _ = inference("qwen3-8b", context=32768)
    assert rows["kv_tok"].value == 147_456
    assert rows["M_kv"].value == 147_456 * 32768
    assert rows["M_w_inf"].value == 8_190_735_360 * 2
    assert rows["M_inf"].value == rows["M_w_inf"].value + rows["M_kv"].value


def test_defaults_are_one_sequence_in_bf16_and_say_so():
    rows, _ = inference("qwen3-8b", context=1)
    assert (rows["B"].value, rows["w_bits"].value, rows["kv_bits"].value) == (1, 16, 16)
    assert rows["w_bits"].note == "default: BF16" and rows["B"].note == "default: one sequence"


def test_options_scale_weights_and_cache():
    rows, symbols = inference("qwen3-8b", context=1000, batch=4, weight_bits=4.5, kv_bits=8)
    assert rows["M_w_inf"].value == symbols["P_total"] * 4.5 / 8
    assert rows["M_kv"].value == 36 * 2048 * 1 * 1000 * 4


def test_mla_caches_the_latent_and_drops_mtp_modules():
    rows, symbols = inference("deepseek-v3-671b", context=4096)
    assert rows["kv_w"].value == 512 + 64
    assert rows["M_w_inf"].value == (symbols["P_total"] - symbols["P_mtp"]) * 2
    assert "all experts resident" in rows["M_w_inf"].note and "MTP" in rows["M_w_inf"].note


def test_sliding_window_layers_cache_at_most_the_window():
    rows, symbols = inference("gemma-3-1b", context=32768)
    full, swa, window = symbols["L_full"], symbols["L_swa"], symbols["W"]
    assert rows["M_kv"].value == 512 * 2 * (full * 32768 + swa * window)
    short, _ = inference("gemma-3-1b", context=100)
    assert short["M_kv"].value == short["kv_tok"].value * 100


def test_short_conv_state_does_not_grow_with_context():
    small, _ = inference("lfm2-1.2b", context=10)
    large, symbols = inference("lfm2-1.2b", context=10000)
    assert small["M_state"].value == large["M_state"].value
    assert large["M_state"].value == symbols["L_conv"] * symbols["d"] * symbols["k_conv"] * 2
    assert "attention layers only" in large["kv_tok"].note
    assert "M_state" not in inference("qwen3-8b", context=10)[0]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"batch": 2}, "the inference estimate needs --context"),
        ({"context": 0}, "--context 0: must be 1 to 4096 (the model's context)"),
        ({"context": 4097}, "--context 4097: must be 1 to 4096"),
        ({"context": 10, "batch": 0}, "--batch 0: must be 1 to 1000000"),
        ({"context": 10, "weight_bits": 0}, "--weight-bits 0: must be a finite number above 0"),
        ({"context": 10, "kv_bits": 33}, "--kv-bits 33: must be at most 32"),
    ],
)
def test_rejects_missing_or_out_of_range_options(options, message):
    with pytest.raises(OptionError, match=re.escape(message)):
        inference_symbols(InferenceOptions(**options), 4096)


def test_weight_note_says_scales_are_in_the_bits():
    rows, _ = inference("qwen3-8b", context=1, weight_bits=4.5)
    assert rows["M_w_inf"].note == "quantization scales count only as far as w_bits includes them"
