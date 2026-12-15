"""Command line: `llm-arch` and its commands."""

import json
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from llm_arch_cli.hub import HubError
from llm_arch_cli.sources import HF_OPTIONS, Loaded, load_source

app = typer.Typer(no_args_is_help=True, add_completion=False)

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


def report(loaded: Loaded) -> None:
    """Import warnings and `--set` changes, on stderr so stdout stays clean."""
    for change in loaded.changes:
        prefix = "warning: " if change.replaced else ""
        typer.echo(f"{prefix}{change.describe()}", err=True)
    for warning in loaded.warnings:
        typer.echo(f"warning: {warning}", err=True)


@app.callback()
def main() -> None:
    """Parameters, memory and training estimates of decoder-only Transformer LLMs."""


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
    try:
        loaded = load_source(
            hf_config=hf_config, hf_repo=hf_repo, sets=sets or [], allowed=HF_OPTIONS
        )
    except (ValueError, LookupError, OSError, HubError) as error:
        fail(error)
    report(loaded)
    text = json.dumps(loaded.data, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        sys.stdout.write(text)
        return
    try:
        output.write_text(text, encoding="utf-8")
    except OSError as error:
        fail(error)
    typer.echo(f"wrote {output}", err=True)
