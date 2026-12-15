"""Command line: `llm-arch` and its commands."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from llm_arch_cli.expr import format_number
from llm_arch_cli.hardware import (
    Hardware,
    hardware_rows,
    hardware_symbols,
    list_profiles,
    resolve_hardware,
)
from llm_arch_cli.hub import HubError
from llm_arch_cli.memory import InferenceOptions, inference_rows, inference_symbols
from llm_arch_cli.model import Model
from llm_arch_cli.options import any_given
from llm_arch_cli.output import Section, render_json, render_text
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import load_preset, preset_names
from llm_arch_cli.rows import Row, Rows
from llm_arch_cli.sources import HF_OPTIONS, Loaded, load_source
from llm_arch_cli.training import TrainingOptions, training_rows, training_symbols
from llm_arch_cli.training_memory import per_device_rows, training_memory_rows
from llm_arch_cli.training_memory_options import (
    TrainingMemoryOptions,
    resolve_choices,
    training_memory_symbols,
)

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


def attempt[**P, T](call: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """The call's result, or its error as one line on stderr and exit code 1."""
    try:
        return call(*args, **kwargs)
    except (ValueError, LookupError, OSError, HubError) as error:
        fail(error)


def _sections(
    model: Model,
    machine: Hardware | None,
    training: TrainingOptions,
    inference: InferenceOptions,
    train_memory: TrainingMemoryOptions,
) -> list[Section]:
    """The result: the model, then each estimate its options ask for.

    The sections share one symbol table, so a later section's formulas can name an earlier
    section's rows. Invalid options end the command with a one-line error.
    """
    context = model.max_position_embeddings
    training_given = attempt(training_symbols, training, context, machine)
    inference_given = any_given(inference) and attempt(inference_symbols, inference, context)
    choices = attempt(resolve_choices, train_memory) if any_given(train_memory) else None
    memory_given = choices and attempt(
        training_memory_symbols,
        train_memory,
        choices,
        seq_len_given=training.seq_len is not None,
        hardware_given=machine is not None,
    )
    rows = model_rows(model)
    sections: list[Section] = [("Model", rows.properties), ("Parameters", rows.parameters)]
    if machine is not None:
        rows.symbols.update(hardware_symbols(machine))
        sections.append(("Hardware", hardware_rows(machine, Rows(rows.symbols))))
    if machine is not None or any_given(training):
        rows.symbols.update(training_given)
        sections.append(("Training", training_rows(Rows(rows.symbols), model)))
    if inference_given:
        rows.symbols.update(inference_given)
        sections.append(("Inference memory", inference_rows(Rows(rows.symbols), model)))
    if memory_given:
        rows.symbols.update(memory_given)
        memory = training_memory_rows(Rows(rows.symbols), model, choices)
        sections.append(("Training memory, one GPU", memory))
        if machine is not None:
            per_device = per_device_rows(Rows(rows.symbols), choices)
            sections.append(("Training memory per device", per_device))
    return sections


def fit_warnings(sections: list[Section]) -> list[str]:
    """A warning when the training run does not fit in a device's memory."""
    for _, items in sections:
        for item in items:
            if isinstance(item, Row) and item.id == "fit" and item.value > 100:
                share = format_number(round(item.value, 1))
                need = f"the training run needs {share} % of each device's memory"
                return [f"warning: {need}: it does not fit"]
    return []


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
    tokens: Annotated[
        float | None,
        typer.Option(
            "--tokens",
            help="Training tokens, e.g. 15e12. Default: Chinchilla's 20 per active parameter.",
        ),
    ] = None,
    tokens_per_param: Annotated[
        float | None,
        typer.Option("--tokens-per-param", help="Training tokens per active parameter."),
    ] = None,
    flops: Annotated[
        float | None,
        typer.Option("--flops", help="Compute budget in FLOPs, e.g. 1e24: the tokens it buys."),
    ] = None,
    days: Annotated[
        float | None,
        typer.Option("--days", help="Time budget on the hardware: the tokens it buys."),
    ] = None,
    budget: Annotated[
        float | None,
        typer.Option("--budget", help="Money budget at the hardware's price: the tokens it buys."),
    ] = None,
    seq_len: Annotated[
        int | None,
        typer.Option("--seq-len", help="Training sequence length; adds the attention FLOPs."),
    ] = None,
    context: Annotated[
        int | None,
        typer.Option("--context", help="Tokens held per sequence: adds inference memory."),
    ] = None,
    batch: Annotated[
        int | None, typer.Option("--batch", help="Sequences served at once (default 1).")
    ] = None,
    weight_bits: Annotated[
        float | None,
        typer.Option(
            "--weight-bits", help="Bits per weight, e.g. 4.5 for a 4-bit quant (default 16)."
        ),
    ] = None,
    kv_bits: Annotated[
        float | None,
        typer.Option("--kv-bits", help="Bits per cached key or value (default 16)."),
    ] = None,
    method: Annotated[
        str | None,
        typer.Option("--method", help="Training memory: full, lora or qlora (default full)."),
    ] = None,
    precision: Annotated[
        str | None,
        typer.Option("--precision", help="fp32, amp, bf16_master or bf16_pure (default amp)."),
    ] = None,
    optimizer: Annotated[
        str | None,
        typer.Option("--optimizer", help="adamw, adamw8, lion, sgdm or sgd (default adamw)."),
    ] = None,
    micro_batch: Annotated[
        int | None, typer.Option("--micro-batch", help="Sequences per step on one GPU (default 1).")
    ] = None,
    checkpointing: Annotated[
        bool | None,
        typer.Option(
            "--checkpointing/--no-checkpointing", help="Gradient checkpointing (default off)."
        ),
    ] = None,
    attention: Annotated[
        str | None, typer.Option("--attention", help="flash or eager (default flash).")
    ] = None,
    loss: Annotated[
        str | None, typer.Option("--loss", help="standard or fused (default standard).")
    ] = None,
    lora_rank: Annotated[
        int | None, typer.Option("--lora-rank", help="LoRA rank (default 16).")
    ] = None,
    lora_targets: Annotated[
        str | None,
        typer.Option("--lora-targets", help="all, attention or mlp matrices (default all)."),
    ] = None,
    double_quant: Annotated[
        bool | None,
        typer.Option(
            "--double-quant/--no-double-quant", help="QLoRA double quantization (default on)."
        ),
    ] = None,
    overhead: Annotated[
        int | None, typer.Option("--overhead", help="Framework overhead, percent (default 10).")
    ] = None,
    sharding: Annotated[
        str | None,
        typer.Option(
            "--sharding", help="With hardware: zero3, zero2, zero1 or none (default zero3)."
        ),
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
        # The enum lives in typer's private Click copy, so it is compared by name.
        sources = (ctx.get_parameter_source(name) for name in ctx.params)
        if any(source is not None and source.name != "DEFAULT" for source in sources):
            fail(
                ValueError(f"model options go without a command, not with {ctx.invoked_subcommand}")
            )
        return
    loaded = attempt(
        load_source,
        arch_model=arch_model, hf_config=hf_config, hf_repo=hf_repo, preset=preset, sets=sets or [],
    )  # fmt: skip
    machine = attempt(resolve_hardware, hardware, overrides)
    training = TrainingOptions(tokens, tokens_per_param, flops, days, budget, seq_len)
    inference = InferenceOptions(context, batch, weight_bits, kv_bits)
    train_memory = TrainingMemoryOptions(
        method, precision, optimizer, micro_batch, checkpointing, attention, loss, lora_rank,
        lora_targets, double_quant, overhead, sharding,
    )  # fmt: skip
    sections = _sections(loaded.model, machine, training, inference, train_memory)
    name, found = loaded.model.name, notes(loaded) + fit_warnings(sections)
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
    loaded = attempt(
        load_source, hf_config=hf_config, hf_repo=hf_repo, sets=sets or [], allowed=HF_OPTIONS
    )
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
