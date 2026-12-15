"""Rendering of result rows for people."""

from collections.abc import Sequence

from llm_arch_cli.expr import format_number
from llm_arch_cli.rows import Fact, Row

UNIT_SUFFIX = {"percent": " %"}

type Section = tuple[str, Sequence[Row | Fact]]


def _value(item: Row | Fact) -> str:
    if isinstance(item, Fact):
        return item.text
    return format_number(item.value) + UNIT_SUFFIX.get(item.unit, "")


def render_text(title: str, sections: Sequence[Section], notes: Sequence[str] = ()) -> str:
    """An aligned table per section, then the notes (import warnings, `--set` changes)."""
    width = max((len(item.label) for _, items in sections for item in items), default=0)
    lines = [title]
    for heading, items in sections:
        lines += ["", heading]
        for item in items:
            line = f"  {item.label:<{width}}  {_value(item)}"
            if isinstance(item, Row) and item.note:
                line += f"  ({item.note})"
            lines.append(line)
    if notes:
        lines += ["", "Notes", *(f"  {note}" for note in notes)]
    return "\n".join(lines) + "\n"
