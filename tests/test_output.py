import json

import pytest

from llm_arch_cli.output import display, render_json, render_text
from llm_arch_cli.rows import Fact, Row

TOTAL = Row("P_total", "Total parameters", "P_emb + P_head", "5 + 7", 8_190_735_360, "params")
SHARE = Row("share", "Share", "a / b · 100", "1 / 3 · 100", 100 / 3, "percent", "of all")
SMALL = Row("P_norm", "Norms", "N_norm · d", "2 · 64", 128, "params")
RATIO = Row("r", "Ratio", "a / b", "2 / 3", 2 / 3, "ratio")
FACT = Fact("attn_type", "Attention type", "GQA (grouped-query)", "n_kv < n_q")
SECTIONS = [("Model", [FACT, RATIO]), ("Parameters", [TOTAL, SHARE, SMALL])]


def test_display_groups_digits_and_adds_human_units():
    assert display(TOTAL) == "8 190 735 360  ≈ 8.19 B"
    assert display(SMALL) == "128"
    assert display(SHARE) == "33.3 %"
    assert display(RATIO) == "0.667"


def test_human_units_pick_the_scale_after_rounding():
    def human(value):
        return display(Row("p", "p", "x", "x", value, "params"))

    assert human(999_600_000_000).endswith("≈ 1 T")
    assert human(999_999).endswith("≈ 1 M")
    assert human(999_000).endswith("999\u202f000")
    assert human(1_500_000).endswith("≈ 1.5 M")
    assert human(2 * 10**15).endswith("≈ 2000 T")


def test_text_table_aligns_labels_and_ends_with_notes():
    text = render_text("Qwen3 8B", SECTIONS, ["warning: something"])
    lines = text.splitlines()
    assert lines[:3] == ["Qwen3 8B", "", "Model"]
    assert lines[3] == "  Attention type    GQA (grouped-query)"
    assert lines[-2:] == ["Notes", "  warning: something"]
    assert "  Share             33.3 %  (of all)" in lines
    assert "P_emb" not in text


def test_explain_adds_formulas_and_rules():
    lines = render_text("m", SECTIONS, explain=True).splitlines()
    total = lines.index(next(line for line in lines if line.startswith("  Total parameters")))
    assert lines[total + 1].strip() == "P_total = P_emb + P_head"
    assert lines[total + 2].strip() == "= 5 + 7"
    assert lines[total + 2].index("=") == lines[total + 1].index("=")
    assert any(line.strip() == "rule: n_kv < n_q" for line in lines)


def test_explain_skips_the_substituted_line_when_it_says_nothing_new():
    same = Row("L_att", "Attention layers", "36", "36", 36, "count")
    lines = render_text("m", [("Model", [same])], explain=True).splitlines()
    assert lines[-1].strip() == "L_att = 36"


def test_json_keeps_raw_values_and_formulas():
    data = json.loads(render_json("m", SECTIONS, ["n"]))
    assert data["notes"] == ["n"]
    share = data["sections"]["parameters"][1]
    assert share == {"id": "share", "label": "Share", "value": 100 / 3, "unit": "percent",
                     "formula": "a / b · 100", "substituted": "1 / 3 · 100", "note": "of all"}  # fmt: skip
    assert data["sections"]["model"][0]["rule"] == "n_kv < n_q"


@pytest.mark.parametrize(
    ("value", "unit", "shown"),
    [(0.17361, "hours", "0.174 h"), (0.0072338, "days", "0.00723 days"), (868.054, "days", "868 days"),
     (20831.27, "hours", "20\u202f831.3 h")],
)  # fmt: skip
def test_durations_keep_three_significant_digits_when_short(value, unit, shown):
    assert display(Row("t", "t", "x", "x", value, unit)) == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (512, "512 B"),
        (1_048_575, "1\u202f048\u202f575 B  ≈ 1 MiB"),
        (147_456, "147 456 B  ≈ 144 KiB"),
        (16_381_470_720, "16 381 470 720 B  ≈ 15.3 GiB"),
    ],
)
def test_bytes_add_binary_units_from_a_kibibyte(value, shown):
    assert display(Row("m", "m", "x", "x", value, "bytes")) == shown
