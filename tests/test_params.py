from pathlib import Path

import pytest

from llm_arch_cli.expr import evaluate
from llm_arch_cli.model import load_model
from llm_arch_cli.params import model_rows
from llm_arch_cli.rows import Fact, Row

FIXTURES = Path(__file__).parent / "fixtures" / "models"

# Hub safetensors counts, minus what safetensors stores beyond parameters.
HUB_COUNTS = {
    "gpt-2-124m": 137_022_720 - 12 * 1024 * 1024,  # L causal-mask buffers of P × P
    "qwen3-0-6b": 751_632_384 - 151_936 * 1024,  # the tied LM head stored a second time
    "qwen3-8b": 8_190_735_360,
    "qwen3-30b-a3b": 30_532_122_624,
    "gemma-3-1b": 999_885_952,
    "lfm2-1-2b": 1_170_340_608,
    "deepseek-v2-lite-16b": 15_706_484_224,
    "deepseek-v3-671b": 684_489_845_504,
}


def rows_of(name: str):
    return model_rows(load_model(FIXTURES / f"{name}.json"))


def value(rows: list, id: str):
    return next(r.value for r in rows if isinstance(r, Row) and r.id == id)


def fact(rows: list, id: str) -> str:
    return next(r.text for r in rows if isinstance(r, Fact) and r.id == id)


@pytest.mark.parametrize(("name", "expected"), HUB_COUNTS.items())
def test_total_matches_the_hub_safetensors_count(name, expected):
    assert value(rows_of(name).parameters, "P_total") == expected


@pytest.mark.parametrize("name", HUB_COUNTS)
def test_every_row_is_its_formula_evaluated_on_the_symbols(name):
    result = rows_of(name)
    for row in result.properties + result.parameters:
        if isinstance(row, Row):
            assert evaluate(row.formula, result.symbols) == row.value, row.id
            assert row.substituted and row.formula


def test_dense_model_rows():
    result = rows_of("qwen3-8b")
    p = result.parameters
    assert value(p, "P_attn") == 4096 * 32 * 128 + 2 * 4096 * 8 * 128 + 32 * 128 * 4096 + 2 * 128
    assert value(p, "P_mlp") == 3 * 4096 * 12288
    assert value(p, "P_head") == 151936 * 4096
    assert value(p, "P_active") == value(p, "P_total")
    assert value(result.properties, "q_per_kv") == 4
    assert fact(result.properties, "attn_type") == "GQA (grouped-query)"
    assert fact(result.properties, "mlp_type").startswith("SwiGLU")
    ids = {r.id for r in p}
    assert not ids & {"P_pos", "P_conv", "P_moe", "P_mtp", "P_moe_all", "P_conv_all"}


def test_total_formula_lists_only_components_the_model_has():
    total = next(r for r in rows_of("qwen3-8b").parameters if r.id == "P_total")
    assert total.formula == "P_emb + P_attn_all + P_mlp_all + P_norm_all + P_head"


def test_moe_active_parameters():
    p = rows_of("qwen3-30b-a3b").parameters
    assert value(p, "P_active") == pytest.approx(3.35e9, rel=0.01)
    assert "P_mlp" not in {r.id for r in p}


def test_mla_with_mtp():
    result = rows_of("deepseek-v3-671b")
    p = result.parameters
    assert fact(result.properties, "attn_type") == "MLA (multi-head latent)"
    assert value(p, "P_mtp") > 0
    assert value(p, "P_active") == pytest.approx(37.5e9, rel=0.02)
    assert value(result.properties, "L_dense") == 3


def test_tied_head_and_learned_positions():
    p = rows_of("gpt-2-124m").parameters
    head = next(r for r in p if r.id == "P_head")
    assert head.value == 0 and head.note and "tied" in head.note
    assert value(p, "P_pos") == 1024 * 768
    nonemb = next(r for r in p if r.id == "P_nonemb")
    assert nonemb.formula == "P_total − P_emb − P_pos − P_head"


def test_short_conv_and_sliding_window_layers():
    lfm = rows_of("lfm2-1-2b")
    assert value(lfm.properties, "L_att") == 6
    assert value(lfm.parameters, "P_conv_all") > 0
    gemma = rows_of("gemma-3-1b")
    assert value(gemma.properties, "L_full") == 4
    assert fact(gemma.properties, "sliding_window") == "512 tokens in 22 of 26 layers"
