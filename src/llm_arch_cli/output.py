"""Rendering of result rows: an aligned table for people, JSON for scripts."""

import json
from collections.abc import Sequence
from typing import assert_never

from llm_arch_cli.expr import Number, format_number
from llm_arch_cli.rows import Fact, Row

type Section = tuple[str, Sequence[Row | Fact]]

SCALES = ((10**12, "T"), (10**9, "B"), (10**6, "M"))
BINARY = ((2**40, "TiB"), (2**30, "GiB"), (2**20, "MiB"), (2**10, "KiB"))


def _human(value: Number, scales: Sequence[tuple[int, str]]) -> str:
    """`≈ 8.19 B` or `≈ 15.3 GiB` in the largest scale reached, empty below the smallest."""
    for scale, suffix in scales:
        scaled = abs(value) / scale
        # The scale is chosen after rounding, so 999.6 B reads 1 T, not 1e+03 B.
        text = f"{scaled:.3g}"
        if float(text) >= 1:
            if "e" in text:
                text = f"{scaled:.0f}"
            return f"≈ {'-' if value < 0 else ''}{text} {suffix}"
    return ""


def _duration(value: Number) -> str:
    """Three significant digits below 1000 (0.174 h, 868 days), else one decimal."""
    if abs(value) < 1000:
        return format_number(float(f"{value:.3g}"))
    return format_number(round(value, 1))


def display(row: Row) -> str:
    """The value as people read it; the exact value stays in `--json` and `--explain`."""
    match row.unit:
        case "params" | "count":
            human = _human(row.value, SCALES)
            return format_number(row.value) + (f"  {human}" if human else "")
        case "percent":
            return f"{format_number(round(row.value, 1))} %"
        case "ratio":
            return format_number(round(row.value, 3))
        case "flops":
            mantissa, exponent = f"{row.value:.3e}".split("e")
            return f"{float(mantissa):g} × 10^{int(exponent)} FLOPs"
        case "bytes":
            human = _human(row.value, BINARY)
            return f"{format_number(row.value)} B" + (f"  {human}" if human else "")
        case "hours":
            return f"{_duration(row.value)} h"
        case "days":
            return f"{_duration(row.value)} days"
        case "money":
            return format_number(round(row.value, 2))
        case "tflops":
            return f"{format_number(row.value)} TFLOPS"
        case "per_hour":
            return f"{format_number(round(row.value, 2))} per hour"
        case _:
            assert_never(row.unit)


def render_text(
    title: str, sections: Sequence[Section], notes: Sequence[str] = (), explain: bool = False
) -> str:
    """An aligned table per section, then the notes (import warnings, `--set` changes).

    With `explain`, every number is followed by its formula in symbols and with numbers filled
    in, and every fact by the rule it follows from.
    """
    width = max((len(item.label) for _, items in sections for item in items), default=0)
    lines = [title]
    for heading, items in sections:
        lines += ["", heading]
        for item in items:
            value = item.text if isinstance(item, Fact) else display(item)
            line = f"  {item.label:<{width}}  {value}"
            if isinstance(item, Row) and item.note:
                line += f"  ({item.note})"
            lines.append(line)
            if not explain:
                continue
            indent = " " * (width + 4)
            if isinstance(item, Fact):
                lines.append(f"{indent}rule: {item.rule}")
            else:
                lines.append(f"{indent}{item.id} = {item.formula}")
                if item.substituted != item.formula:
                    lines.append(f"{indent}{' ' * len(item.id)} = {item.substituted}")
    if notes:
        lines += ["", "Notes", *(f"  {note}" for note in notes)]
    return "\n".join(lines) + "\n"


def _item_json(item: Row | Fact) -> dict[str, object]:
    if isinstance(item, Fact):
        return {"id": item.id, "label": item.label, "text": item.text, "rule": item.rule}
    data: dict[str, object] = {
        "id": item.id,
        "label": item.label,
        "value": item.value,
        "unit": item.unit,
        "formula": item.formula,
        "substituted": item.substituted,
    }
    if item.note:
        data["note"] = item.note
    return data


def render_json(name: str, sections: Sequence[Section], notes: Sequence[str] = ()) -> str:
    """Raw values with formulas, sections keyed by their heading in lower case."""
    data = {
        "name": name,
        "sections": {
            heading.lower(): [_item_json(item) for item in items] for heading, items in sections
        },
        "notes": list(notes),
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
