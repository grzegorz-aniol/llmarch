"""Hardware profiles: the machine a model would be trained on, kept out of the model file.

A profile is a JSON file named by `--hardware PATH`, or by a name looked up in the user's folder,
then among the profiles shipped with the package. Options override single values, or give all of
them without a profile.
"""

import json
import re
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from llm_arch_cli.rows import Fact, Row, Rows
from llm_arch_cli.schema import SchemaError, build
from llm_arch_cli.settings import hardware_dir

SHIPPED = files("llm_arch_cli") / "data" / "hardware"
PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
# Options that replace a profile value, by field.
OPTIONS = {
    "devices": "--devices",
    "tflops_per_device": "--tflops-per-device",
    "mfu": "--mfu",
    "price_per_hour": "--price-per-hour",
}
REQUIRED_OPTIONS = ("devices", "tflops_per_device", "mfu")


class HardwareError(SchemaError):
    """A hardware profile or option set that does not describe a machine."""


class HardwareOptionsError(ValueError):
    """Hardware options that are incomplete without a profile."""


class ProfileNotFound(LookupError):
    """No profile of that name."""


@dataclass(frozen=True, slots=True)
class Hardware:
    """Devices, their peak dense BF16 compute, and the share of it a run achieves."""

    name: str
    devices: int = field(metadata={"min": 1})
    tflops_per_device: float = field(metadata={"above": 0})
    mfu: float = field(metadata={"above": 0, "max": 1})
    device: str | None = None
    price_per_hour: float | None = field(default=None, metadata={"min": 0})
    memory_gb_per_device: float | None = field(default=None, metadata={"above": 0})
    source: str | None = field(default=None, metadata={"max_length": 500})
    note: str | None = field(default=None, metadata={"max_length": 1000})


def _profile_file(value: str) -> tuple[Traversable, str]:
    """The profile file of a path or a name, and how to name it in messages."""
    if value.endswith(".json") or "/" in value:
        return Path(value), value
    if not PROFILE_NAME.fullmatch(value):
        raise ProfileNotFound(f"{value!r} is neither a path ending in .json nor a profile name")
    for folder in (hardware_dir(), SHIPPED):
        candidate = folder / f"{value}.json"
        if candidate.is_file():
            return candidate, f"profile {value}"
    raise ProfileNotFound(
        f"No hardware profile {value!r} in {hardware_dir()} or the shipped ones: "
        "`llm-arch hardware` lists them"
    )


def _read(file: Traversable, source: str) -> object:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise HardwareError([f"not valid JSON: {error}"], source) from error


def parse_hardware(data: object, source: str) -> Hardware:
    """Validate a decoded profile.

    Raises:
        HardwareError: Listing every missing, unknown, mistyped or out-of-range field.
    """
    problems: list[str] = []
    hardware = build(Hardware, data, problems)
    if hardware is None:
        raise HardwareError(problems, source)
    return hardware


def resolve_hardware(profile: str | None, overrides: dict[str, float | None]) -> Hardware | None:
    """The hardware from a profile and options, or None when neither is given.

    Raises:
        ProfileNotFound: For a profile name that is in no folder.
        HardwareError: For an invalid profile or option value.
        HardwareOptionsError: For options that are incomplete without a profile.
        OSError: When a profile path cannot be read.
    """
    given = {key: value for key, value in overrides.items() if value is not None}
    if profile is None and not given:
        return None
    if profile is None:
        missing = [OPTIONS[key] for key in REQUIRED_OPTIONS if key not in given]
        if missing:
            needed = ", ".join(OPTIONS[key] for key in REQUIRED_OPTIONS)
            raise HardwareOptionsError(
                f"without --hardware, give {needed} (missing: {', '.join(missing)})"
            )
        name = f"{given['devices']:g} × {given['tflops_per_device']:g} TFLOPS"
        return parse_hardware({"name": name, **given}, "hardware options")
    file, source = _profile_file(profile)
    data = _read(file, source)
    if isinstance(data, dict):
        data = {**data, **given}
    return parse_hardware(data, source)


@dataclass(frozen=True, slots=True)
class ListedProfile:
    name: str
    folder: str
    hardware: Hardware | None
    problem: str | None


def list_profiles() -> list[ListedProfile]:
    """Every profile found, the user's first; a user profile shadows a shipped one of its name."""
    found: dict[str, ListedProfile] = {}
    for label, folder in (("user", hardware_dir()), ("shipped", SHIPPED)):
        if not folder.is_dir():
            continue
        for file in sorted(folder.iterdir(), key=lambda f: f.name):
            name = file.name.removesuffix(".json")
            if not file.name.endswith(".json") or name in found:
                continue
            try:
                hardware, problem = parse_hardware(_read(file, name), name), None
            except HardwareError as error:
                hardware, problem = None, error.problems[0]
            found[name] = ListedProfile(name, label, hardware, problem)
    return list(found.values())


def hardware_symbols(hw: Hardware) -> dict[str, float]:
    """The hardware under the symbols the training formulas use."""
    symbols: dict[str, float] = {"n_dev": hw.devices, "F_dev": hw.tflops_per_device, "mfu": hw.mfu}
    if hw.price_per_hour is not None:
        symbols["price"] = hw.price_per_hour
    if hw.memory_gb_per_device is not None:
        symbols["mem_gb"] = hw.memory_gb_per_device
    return symbols


def hardware_rows(hw: Hardware, rows: Rows) -> list[Row | Fact]:
    """The Hardware section: what the machine is, and the values the estimates use."""
    rows.fact("hw_name", "Hardware", hw.name, "--hardware, device options")
    if hw.device:
        rows.fact("hw_device", "Device", hw.device, "device")
    rows.add("devices", "Devices", "n_dev", "count")
    rows.add("tflops", "Peak dense BF16 per device", "F_dev", "tflops", hw.source)
    rows.add("mfu_p", "Model FLOPs utilisation (MFU)", "mfu · 100", "percent", "assumed")
    if hw.memory_gb_per_device is not None:
        rows.add("mem_dev", "Memory per device", "mem_gb · 10^9", "bytes", "vendor GB: 10^9 bytes")
    if hw.price_per_hour is not None:
        rows.add("price_p", "Price, all devices", "price", "per_hour")
    if hw.note:
        rows.fact("hw_note", "Note", hw.note, "note")
    return rows.items
