"""Command line: `llm-arch` and its commands."""

import json
import sys
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from llm_arch_cli.hub import HubError
from llm_arch_cli.output import render_json, render_text
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset, preset_names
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
    if ctx.invoked_subcommand:
        options = (arch_model, hf_config, hf_repo, preset, sets)
        if any(v is not None for v in options) or as_json or explain:
            fail(
                ValueError(f"model options go without a command, not with {ctx.invoked_subcommand}")
            )
        return
    loaded = _load(
        arch_model=arch_model, hf_config=hf_config, hf_repo=hf_repo, preset=preset, sets=sets or []
    )
    rows = model_rows(loaded.model)
    sections = [("Model", rows.properties), ("Parameters", rows.parameters)]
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
