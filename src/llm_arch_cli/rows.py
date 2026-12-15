"""Result rows: each number comes with the formula that produced it.

A section builds its rows on a shared dict of symbols. `Rows.add` evaluates a formula, keeps the
formula with the numbers filled in, and stores the value under the row id, so a later formula can
use it as a symbol.
"""

from dataclasses import dataclass
from typing import Literal

from llm_arch_cli.expr import Number, evaluate, substitute

type Unit = Literal[
    "params",
    "count",
    "ratio",
    "percent",
    "tflops",
    "per_hour",
    "flops",
    "hours",
    "days",
    "money",
    "bytes",
]


@dataclass(frozen=True, slots=True)
class Row:
    """A number, its formula in symbols and with numbers filled in."""

    id: str
    label: str
    formula: str
    substituted: str
    value: Number
    unit: Unit
    note: str | None = None


@dataclass(frozen=True, slots=True)
class Fact:
    """A fact in words, with the rule (fields or symbols) it follows from."""

    id: str
    label: str
    text: str
    rule: str


class Rows:
    """Rows of one section, evaluated against symbols shared between sections."""

    def __init__(self, symbols: dict[str, Number]) -> None:
        self.symbols = symbols
        self.items: list[Row | Fact] = []

    def add(self, id: str, label: str, formula: str, unit: Unit, note: str | None = None) -> Number:
        if id in self.symbols:
            raise ValueError(f"Row {id} would overwrite the symbol {id}")
        value = evaluate(formula, self.symbols)
        substituted = substitute(formula, self.symbols)
        self.items.append(Row(id, label, formula, substituted, value, unit, note))
        self.symbols[id] = value
        return value

    def fact(self, id: str, label: str, text: str, rule: str) -> None:
        self.items.append(Fact(id, label, text, rule))
