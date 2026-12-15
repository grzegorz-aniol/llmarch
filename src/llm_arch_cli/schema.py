"""Validation of a JSON object against a frozen dataclass, shared by model files and profiles.

A field without a default is required; a field defaulting to None may be absent; a field typed
`X | None` without a default is required and may be null. Field metadata adds rules: `min`,
`max`, `above` (exclusive minimum), `max_length`, and `pattern` with its `pattern_hint`. Every
problem names the field by its dotted path; nothing is filled in or clamped.
"""

import difflib
import json
import math
import re
import types
from dataclasses import fields, is_dataclass
from typing import Any, Literal, get_args, get_origin, get_type_hints

MAX_INT = 10**12
MAX_TEXT = 120
MAX_SHOWN = 40


class SchemaError(ValueError):
    """A JSON object that does not fit its schema; lists every problem found."""

    def __init__(self, problems: list[str], source: str) -> None:
        self.problems = problems
        super().__init__(f"Invalid {source}:\n" + "\n".join(f"- {p}" for p in problems))


def _type_name(kind: Any) -> str:
    if get_origin(kind) is Literal:
        return "one of " + ", ".join(f'"{v}"' for v in get_args(kind))
    if is_dataclass(kind):
        return "an object"
    names = {int: "an integer", float: "a number", bool: "true or false", str: "a string"}
    return names[kind]


def _check_number(path: str, value: float, rules: dict, problems: list[str]) -> bool:
    if (minimum := rules.get("min")) is not None and value < minimum:
        problems.append(f"{path} = {value}: must be at least {minimum}")
    elif (above := rules.get("above")) is not None and value <= above:
        problems.append(f"{path} = {value}: must be above {above}")
    elif value > (maximum := rules.get("max", MAX_INT)):
        problems.append(f"{path} = {value}: must be at most {maximum}")
    else:
        return True
    return False


def _check_text(path: str, value: str, rules: dict, problems: list[str]) -> bool:
    longest = rules.get("max_length", MAX_TEXT)
    if not value.strip() or len(value) > longest or not value.isprintable():
        problems.append(f"{path}: must be 1 to {longest} printable characters")
    elif (pattern := rules.get("pattern")) and not re.fullmatch(pattern, value):
        problems.append(f'{path} = "{value}": must look like {rules["pattern_hint"]}')
    else:
        return True
    return False


def _check_value(path: str, kind: Any, value: object, rules: dict, problems: list[str]) -> object:
    """Return the value converted to its type, or None after adding a problem."""
    if is_dataclass(kind):
        return _build(kind, value, f"{path}.", problems)
    # JSON true is a Python bool, which is an int subclass: never a number here.
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if get_origin(kind) is Literal:
        if isinstance(value, str) and value in get_args(kind):
            return value
    elif kind is bool:
        if isinstance(value, bool):
            return value
    elif kind is int:
        if number and isinstance(value, int):
            return value if _check_number(path, value, rules, problems) else None
    elif kind is float:
        if number and math.isfinite(value):
            return value if _check_number(path, value, rules, problems) else None
    elif kind is str:
        if isinstance(value, str):
            return value if _check_text(path, value, rules, problems) else None
    shown = json.dumps(value)
    shown = shown if len(shown) <= MAX_SHOWN else shown[: MAX_SHOWN - 1] + "…"
    problems.append(f"{path} = {shown}: must be {_type_name(kind)}")
    return None


def _split_optional(kind: Any) -> tuple[Any, bool]:
    """Return the type without None, and whether null was allowed."""
    if isinstance(kind, types.UnionType):
        rest = [a for a in get_args(kind) if a is not type(None)]
        return rest[0], len(rest) < len(get_args(kind))
    return kind, False


def _build[T](cls: type[T], data: object, prefix: str, problems: list[str]) -> T | None:
    if not isinstance(data, dict):
        problems.append(f"{prefix.rstrip('.') or 'the file'}: must be a JSON object")
        return None
    hints = get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}
    values: dict[str, object] = {}
    ok = True
    for key in data:
        if key not in known:
            close = difflib.get_close_matches(key, known, n=1)
            hint = f' (did you mean "{close[0]}"?)' if close else ""
            problems.append(f"{prefix}{key}: unknown key{hint}")
            ok = False
    for name, spec in known.items():
        path = f"{prefix}{name}"
        kind, nullable = _split_optional(hints[name])
        may_be_absent = spec.default is None
        if name not in data:
            if not may_be_absent:
                problems.append(f"{path}: required field is missing")
                ok = False
            continue
        value = data[name]
        if value is None and nullable and not may_be_absent:
            values[name] = None
            continue
        checked = _check_value(path, kind, value, dict(spec.metadata), problems)
        ok = ok and checked is not None
        values[name] = checked
    return cls(**values) if ok else None


def build[T](cls: type[T], data: object, problems: list[str]) -> T | None:
    """Check `data` against `cls`: types, ranges, required and unknown keys.

    Returns the instance, or None after adding every problem found to `problems`.
    """
    return _build(cls, data, "", problems)
