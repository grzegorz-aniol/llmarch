"""Command line: `llm-arch` and its commands."""

import json
import sys
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from llm_arch_cli.hardware import (
    Hardware,
    hardware_rows,
    hardware_symbols,
    list_profiles,
    resolve_hardware,
)
from llm_arch_cli.hub import HubError
from llm_arch_cli.output import render_json, render_text
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset, preset_names
from llm_arch_cli.rows import Rows
from llm_arch_cli.sources import HF_OPTIONS, Loaded, load_source

app = typer.Typer(no_args_is_help=True, add_completion=False)

ArchModel = Annotated[
    Path | None, typer.Option("--arch-model", help="A model file (complete, no --set).")
]
Preset = Annotated[
    str | None, typer.Option("--preset", help="A model shipped with the tool; see `presets`.")
]
HfConfig = Annotated[
    Path | None, typer.Option("--hf-config", help="A Hugging Face config.json on disk.")
]
HfRepo = Annotated[
    str | None, typer.Option("--hf-repo", metavar="ORG/NAME", help="A Hugging Face Hub repo.")
]
Sets = Annotated[
    list[str] | None,
    typer.Option(
        "--set",
        metavar="KEY=VALUE",
        help="Edit the config.json in memory before the import; repeatable, dotted keys for "
        "nested objects, values parsed as JSON.",
    ),
]


def fail(error: Exception) -> NoReturn:
    typer.echo(f"llm-arch: {error}", err=True)
    raise typer.Exit(1)


def _load(**options: Any) -> Loaded:
    """The model from the source options, or a one-line error and exit code 1."""
    try:
        return load_source(**options)
    except (ValueError, LookupError, OSError, HubError) as error:
        fail(error)


def _hardware(profile: str | None, overrides: dict[str, float | None]) -> Hardware | None:
    """The hardware from `--hardware` and its options, or a one-line error and exit code 1."""
    try:
        return resolve_hardware(profile, overrides)
    except (ValueError, LookupError, OSError) as error:
        fail(error)


def notes(loaded: Loaded) -> list[str]:
    """`--set` changes and import warnings; a replaced config value is a warning."""
    changes = [("warning: " if c.replaced else "") + c.describe() for c in loaded.changes]
    return changes + [f"warning: {w}" for w in loaded.warnings]


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    arch_model: ArchModel = None,
    hf_config: HfConfig = None,
    hf_repo: HfRepo = None,
    preset: Preset = None,
    sets: Sets = None,
    hardware: Annotated[
        str | None,
        typer.Option(
            "--hardware",
            metavar="PATH|NAME",
            help="A hardware profile: a .json path, or a name from `llm-arch hardware`.",
        ),
    ] = None,
    devices: Annotated[
        int | None, typer.Option("--devices", help="Number of devices; overrides the profile.")
    ] = None,
    tflops_per_device: Annotated[
        float | None,
        typer.Option("--tflops-per-device", help="Peak dense BF16 TFLOPS of one device."),
    ] = None,
    mfu: Annotated[
        float | None, typer.Option("--mfu", help="Model FLOPs utilisation, above 0 up to 1.")
    ] = None,
    price_per_hour: Annotated[
        float | None, typer.Option("--price-per-hour", help="Price of all devices per hour.")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Raw values with formulas, as JSON.")
    ] = False,
    explain: Annotated[
        bool, typer.Option("--explain", help="Show the formula behind every number.")
    ] = False,
) -> None:
    """Parameters, memory and training estimates of decoder-only Transformer LLMs.

    The model comes from exactly one of --arch-model, --hf-config, --hf-repo, --preset.
    """
    overrides = {
        "devices": devices,
        "tflops_per_device": tflops_per_device,
        "mfu": mfu,
        "price_per_hour": price_per_hour,
    }
    if ctx.invoked_subcommand:
        options = (arch_model, hf_config, hf_repo, preset, sets, hardware, *overrides.values())
        if any(v is not None for v in options) or as_json or explain:
            fail(
                ValueError(f"model options go without a command, not with {ctx.invoked_subcommand}")
            )
        return
    loaded = _load(
        arch_model=arch_model, hf_config=hf_config, hf_repo=hf_repo, preset=preset, sets=sets or []
    )
    machine = _hardware(hardware, overrides)
    rows = model_rows(loaded.model)
    sections = [("Model", rows.properties), ("Parameters", rows.parameters)]
    if machine is not None:
        rows.symbols.update(hardware_symbols(machine))
        sections.append(("Hardware", hardware_rows(machine, Rows(rows.symbols))))
    name, found = loaded.model.name, notes(loaded)
    if as_json:
        typer.echo(render_json(name, sections, found), nl=False)
    else:
        typer.echo(render_text(name, sections, found, explain), nl=False)


@app.command()
def presets() -> None:
    """List the models shipped with the tool, for --preset."""
    for name in preset_names():
        model = load_preset(name)
        total = model_rows(model).value("P_total")
        typer.echo(f"{name:<22} {model.name:<22} {total / 1e9:>8.2f} B parameters")


@app.command(name="hardware")
def hardware_command() -> None:
    """List the hardware profiles found, for --hardware: the user's, then the shipped ones."""
    for profile in list_profiles():
        if profile.hardware is None:
            typer.echo(f"{profile.name:<16} {profile.folder:<8} invalid: {profile.problem}")
            continue
        hw = profile.hardware
        price = "" if hw.price_per_hour is None else f", {hw.price_per_hour:g} per hour"
        compute = f"{hw.devices} × {hw.tflops_per_device:g} TFLOPS, mfu {hw.mfu:g}{price}"
        typer.echo(f"{profile.name:<16} {profile.folder:<8} {hw.name}: {compute}")


@app.command()
def convert(
    hf_config: HfConfig = None,
    hf_repo: HfRepo = None,
    sets: Sets = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write here instead of stdout.")
    ] = None,
) -> None:
    """Write the model file of a Hugging Face config, to read, edit and keep."""
    loaded = _load(hf_config=hf_config, hf_repo=hf_repo, sets=sets or [], allowed=HF_OPTIONS)
    for note in notes(loaded):
        typer.echo(note, err=True)
    text = json.dumps(loaded.data, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        sys.stdout.write(text)
        return
    try:
        output.write_text(text, encoding="utf-8")
    except OSError as error:
        fail(error)
    typer.echo(f"wrote {output}", err=True)
