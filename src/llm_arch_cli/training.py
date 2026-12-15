"""The training estimate: tokens now; FLOPs, time and cost build on them.

Rough heuristics by design: every assumption is a row or a note next to the number it shapes.
"""

import math
from dataclasses import dataclass

from llm_arch_cli.expr import Number
from llm_arch_cli.rows import Fact, Row, Rows

CHINCHILLA_RATIO = 20
CHINCHILLA = "Chinchilla compute-optimal ratio, Hoffmann et al. 2022"


class TrainingError(ValueError):
    """Training options that contradict each other or are out of range."""


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    tokens: float | None = None
    tokens_per_param: float | None = None

    @property
    def given(self) -> bool:
        return self.tokens is not None or self.tokens_per_param is not None


def _whole(value: float) -> Number:
    """15e12 from the command line is a float; a whole one is shown as an integer."""
    return int(value) if value.is_integer() else value


def training_symbols(options: TrainingOptions) -> dict[str, Number]:
    """The option values under their own symbols, which the rows then name.

    Raises:
        TrainingError: When both token options are given or one is not a finite number above 0.
    """
    if options.tokens is not None and options.tokens_per_param is not None:
        raise TrainingError("give --tokens or --tokens-per-param, not both")
    symbols: dict[str, Number] = {}
    for symbol, option, value in (
        ("D_set", "--tokens", options.tokens),
        ("R_set", "--tokens-per-param", options.tokens_per_param),
    ):
        if value is None:
            continue
        if not (math.isfinite(value) and value > 0):
            raise TrainingError(f"{option} {value:g}: must be a finite number above 0")
        symbols[symbol] = _whole(value)
    return symbols


def training_rows(rows: Rows, moe: bool) -> list[Row | Fact]:
    """The Training section: tokens D and how they relate to the active parameters N."""
    if "D_set" in rows.symbols:
        rows.add("D", "Training tokens", "D_set", "count", "--tokens")
        rows.add("D_per_N", "Tokens per active parameter", "D / P_active", "ratio")
    else:
        if "R_set" in rows.symbols:
            rows.add("R", "Tokens per active parameter", "R_set", "ratio", "--tokens-per-param")
        else:
            rows.add("R", "Tokens per active parameter", str(CHINCHILLA_RATIO), "ratio", CHINCHILLA)
        rows.add("D", "Training tokens", "R · P_active", "count")
    if moe:
        rows.add("D_per_N_all", "Tokens per parameter, all experts", "D / P_total", "ratio")
    return rows.items
