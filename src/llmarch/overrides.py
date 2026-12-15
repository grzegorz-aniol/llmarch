"""`--set KEY=VALUE`: edits of a config.json in memory, before the import.

Keys are config.json keys, dotted for nested objects (`text_config.vocab_size`). A value is parsed
as JSON (number, boolean, null, string in quotes, list, object); anything else is a plain string.
"""

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MISSING = object()


class OverrideError(ValueError):
    """A `--set` that cannot be applied."""


@dataclass(frozen=True, slots=True)
class Change:
    """One applied `--set`: the key, the value before (MISSING if absent) and after."""

    key: str
    old: object
    new: object

    @property
    def replaced(self) -> bool:
        """True when the config had a different value, not only a gap."""
        # Compared as JSON, so 1 and true, or 128 and 128.0, are different values.
        missing = self.old is MISSING or self.old is None
        return not missing and json.dumps(self.old) != json.dumps(self.new)

    def describe(self) -> str:
        new = json.dumps(self.new)
        if self.replaced:
            return f"--set {self.key}={new} replaced the config value {json.dumps(self.old)}"
        if self.old is MISSING or self.old is None:
            return f"--set {self.key}={new} filled a key the config lacks"
        return f"--set {self.key}={new} matches the config value"


def _parse_value(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(
    config: Mapping[str, object], assignments: Sequence[str]
) -> tuple[dict[str, object], list[Change]]:
    """Return a copy of the config with every `KEY=VALUE` applied in order, and the changes.

    Raises:
        OverrideError: For an assignment without `=`, an empty key part, or a dotted key whose
            parent is not an object in the config.
    """
    result = copy.deepcopy(dict(config))
    changes: list[Change] = []
    for assignment in assignments:
        key, sep, text = assignment.partition("=")
        parts = key.split(".")
        if not sep or not all(parts):
            raise OverrideError(
                f"--set {assignment!r}: expected KEY=VALUE, e.g. --set head_dim=128"
            )
        target: dict[str, object] = result
        for depth, part in enumerate(parts[:-1]):
            child = target.get(part)
            if not isinstance(child, dict):
                parent = ".".join(parts[: depth + 1])
                raise OverrideError(f"--set {key}: config.json has no object {parent}")
            target = child
        value = _parse_value(text)
        changes.append(Change(key, target.get(parts[-1], MISSING), value))
        target[parts[-1]] = value
    return result, changes
