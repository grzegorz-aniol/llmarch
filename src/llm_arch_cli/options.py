"""Checks of numeric command-line options, shared by the estimate sections."""

import math
from dataclasses import fields

from llm_arch_cli.expr import Number


def any_given(options: object) -> bool:
    """Whether any field of an options dataclass was given (is not None)."""
    return any(getattr(options, f.name) is not None for f in fields(options))


class OptionError(ValueError):
    """Options that contradict each other or are out of range; the message names the option."""


def positive(option: str, value: float) -> Number:
    """A finite number above 0; a whole one becomes an integer (15e12 arrives as a float)."""
    if not (math.isfinite(value) and value > 0):
        raise OptionError(f"{option} {value:g}: must be a finite number above 0")
    return int(value) if value.is_integer() else value


def whole_in_range(option: str, value: int, low: int, high: int, limit: str = "") -> int:
    """An integer from `low` to `high`; `limit` says what the upper bound is, if anything."""
    if not low <= value <= high:
        meaning = f" ({limit})" if limit else ""
        raise OptionError(f"{option} {value}: must be {low} to {high}{meaning}")
    return value
