"""The training estimate: tokens, FLOPs, and with hardware the time and cost.

Rough heuristics by design: every assumption is a row or a note next to the number it shapes.
"""

import math
from dataclasses import dataclass

from llm_arch_cli.expr import Number
from llm_arch_cli.model import Model
from llm_arch_cli.rows import Fact, Row, Rows

CHINCHILLA_RATIO = 20
CHINCHILLA = "Chinchilla compute-optimal ratio, Hoffmann et al. 2022"
PARAM_FLOPS = (
    "2 forward + 4 backward FLOPs per parameter per token, Kaplan et al. 2020; "
    "embeddings counted, {mtp}"
)
COMPUTE_ONLY = "compute only: no restarts, evaluation or idle time"
ATTN_FLOPS = (
    "QKᵀ and AV over the causal context (half the sequence on average), ×3 for the backward "
    "pass; Kaplan et al. 2020, table 1"
)


class TrainingError(ValueError):
    """Training options that contradict each other or are out of range."""


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    tokens: float | None = None
    tokens_per_param: float | None = None
    seq_len: int | None = None

    @property
    def given(self) -> bool:
        return any(v is not None for v in (self.tokens, self.tokens_per_param, self.seq_len))


def _whole(value: float) -> Number:
    """15e12 from the command line is a float; a whole one is shown as an integer."""
    return int(value) if value.is_integer() else value


def training_symbols(options: TrainingOptions, context: int) -> dict[str, Number]:
    """The option values under their own symbols, which the rows then name.

    Raises:
        TrainingError: When both token options are given, one is not a finite number above 0,
            or the sequence length is not 1 to the model's `context`.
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
    if options.seq_len is not None:
        if not 1 <= options.seq_len <= context:
            raise TrainingError(
                f"--seq-len {options.seq_len}: must be 1 to the model's context, {context}"
            )
        symbols["s_set"] = options.seq_len
    return symbols


def _token_rows(rows: Rows, moe: bool) -> None:
    """Training tokens D and how they relate to the active parameters N."""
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


def _attention_rows(rows: Rows, model: Model) -> None:
    """FLOPs of the attention scores, which grow with the sequence length s."""
    rows.add("s", "Sequence length", "s_set", "count", "--seq-len")
    contexts = "L_att · s"
    if model.sliding_window:
        rows.add(
            "s_swa",
            "Equivalent length, sliding layers",
            "2 · min(s, W) − min(s, W)^2 / s",
            "count",
            "the window W caps the attended context; equals s when s ≤ W",
        )
        contexts = "L_full · s + L_swa · s_swa"
    widths = "d_nope + d_rope + d_v" if model.mla else "2 · d_h"
    formula = f"3 · n_q · ({widths}) · ({contexts}) · D"
    rows.add("C_attn", "Training FLOPs, attention scores", formula, "flops", ATTN_FLOPS)


def training_rows(rows: Rows, model: Model) -> list[Row | Fact]:
    """The Training section: tokens D, and the FLOPs of training on them."""
    _token_rows(rows, model.moe is not None)
    note = PARAM_FLOPS.format(mtp="MTP modules not" if model.mtp else "no MTP modules")
    rows.add("C_param", "Training FLOPs, parameters", "6 · P_active · D", "flops", note)
    if "s_set" in rows.symbols:
        _attention_rows(rows, model)
        rows.add("C", "Training FLOPs", "C_param + C_attn", "flops")
    else:
        rows.add(
            "C",
            "Training FLOPs",
            "C_param",
            "flops",
            "attention scores not counted: give --seq-len",
        )
    if "n_dev" in rows.symbols:
        _time_rows(rows)
    return rows.items


def _time_rows(rows: Rows) -> None:
    """How long the FLOPs take on the hardware, and what that costs when it has a price."""
    rows.add(
        "F_eff", "Achieved throughput, all devices", "n_dev · F_dev · mfu", "tflops", "peak × MFU"
    )
    rows.add("t_h", "Training time", "C / (F_eff · 10^12) / 3600", "hours", COMPUTE_ONLY)
    rows.add("t_d", "Training time in days", "t_h / 24", "days")
    rows.add("dev_h", "Device-hours", "t_h · n_dev", "hours")
    if "price" in rows.symbols:
        note = "--price-per-hour or the profile's price"
        rows.add("cost", "Cost, in the price's currency", "t_h · price", "money", note)
