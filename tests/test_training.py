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


def training(preset, **options):
    model = load_preset(preset)
    symbols = model_rows(model).symbols
    symbols.update(training_symbols(TrainingOptions(**options)))
    return {r.id: r for r in training_rows(Rows(symbols), model.moe is not None)}, symbols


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
    ],
)
def test_rejects_contradicting_or_out_of_range_options(options, message):
    with pytest.raises(TrainingError, match=message):
        training_symbols(TrainingOptions(**options))
