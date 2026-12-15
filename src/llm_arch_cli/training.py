"""The training estimate: tokens, FLOPs, and with hardware the time and cost.

Rough heuristics by design: every assumption is a row or a note next to the number it shapes.
The FLOPs are worked out per token first, so a budget (FLOPs, days or money) can be turned into
the tokens it buys.
"""

import math
from dataclasses import dataclass, fields

from llm_arch_cli.expr import Number
from llm_arch_cli.hardware import Hardware
from llm_arch_cli.model import Model
from llm_arch_cli.rows import Fact, Row, Rows

CHINCHILLA_RATIO = 20
CHINCHILLA = "Chinchilla compute-optimal ratio, Hoffmann et al. 2022"
OPTIMAL = "Chinchilla: C = 6 · N · D with D = 20 · N, Hoffmann et al. 2022"
PARAM_FLOPS = (
    "2 forward + 4 backward FLOPs per parameter per token, Kaplan et al. 2020; "
    "embeddings counted, {mtp}"
)
ATTN_FLOPS = (
    "QKᵀ and AV over the causal context (half the sequence on average), ×3 for the backward "
    "pass; Kaplan et al. 2020, table 1"
)
COMPUTE_ONLY = "compute only: no restarts, evaluation or idle time"
NO_ATTENTION = "attention scores not counted: give --seq-len"

# The options that set the training tokens D, by field: symbol and command-line name.
TOKEN_SOURCES = {
    "tokens": ("D_set", "--tokens"),
    "tokens_per_param": ("R_set", "--tokens-per-param"),
    "flops": ("C_set", "--flops"),
    "days": ("days_set", "--days"),
    "budget": ("budget_set", "--budget"),
}
BUDGETS = ("C_set", "days_set", "budget_set")


class TrainingError(ValueError):
    """Training options that contradict each other or are out of range."""


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    tokens: float | None = None
    tokens_per_param: float | None = None
    flops: float | None = None
    days: float | None = None
    budget: float | None = None
    seq_len: int | None = None

    @property
    def given(self) -> bool:
        return any(getattr(self, f.name) is not None for f in fields(self))


def _whole(value: float) -> Number:
    """15e12 from the command line is a float; a whole one is shown as an integer."""
    return int(value) if value.is_integer() else value


def _hardware_needed(symbol: str, hardware: Hardware | None) -> str | None:
    if symbol in ("days_set", "budget_set") and hardware is None:
        return "needs hardware: give --hardware or --devices, --tflops-per-device, --mfu"
    if symbol == "budget_set" and hardware is not None and not hardware.price_per_hour:
        return "needs a price above 0: give --price-per-hour or a profile with price_per_hour"
    return None


def training_symbols(
    options: TrainingOptions, context: int, hardware: Hardware | None
) -> dict[str, Number]:
    """The option values under their own symbols, which the rows then name.

    Raises:
        TrainingError: When more than one option sets the tokens, a value is not a finite number
            above 0, a budget lacks the hardware or price it needs, or the sequence length is
            not 1 to the model's `context`.
    """
    given = {name: getattr(options, name) for name in TOKEN_SOURCES}
    given = {name: value for name, value in given.items() if value is not None}
    if len(given) > 1:
        names = " and ".join(TOKEN_SOURCES[name][1] for name in given)
        raise TrainingError(f"give one option that sets the training tokens, not {names}")
    symbols: dict[str, Number] = {}
    for name, value in given.items():
        symbol, option = TOKEN_SOURCES[name]
        if not (math.isfinite(value) and value > 0):
            raise TrainingError(f"{option} {value:g}: must be a finite number above 0")
        if problem := _hardware_needed(symbol, hardware):
            raise TrainingError(f"{option} {problem}")
        symbols[symbol] = _whole(value)
    if options.seq_len is not None:
        if not 1 <= options.seq_len <= context:
            raise TrainingError(
                f"--seq-len {options.seq_len}: must be 1 to the model's context, {context}"
            )
        symbols["s_set"] = options.seq_len
    return symbols


def _flops_per_token_rows(rows: Rows, model: Model) -> None:
    """Training FLOPs per token: the parameters' share and, with --seq-len, the attention's."""
    note = PARAM_FLOPS.format(mtp="MTP modules not" if model.mtp else "no MTP modules")
    rows.add("c_param", "FLOPs per token, parameters", "6 · P_active", "flops", note)
    if "s_set" not in rows.symbols:
        rows.add("c_tok", "FLOPs per token", "c_param", "flops", NO_ATTENTION)
        return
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
    formula = f"3 · n_q · ({widths}) · ({contexts})"
    rows.add("c_attn", "FLOPs per token, attention scores", formula, "flops", ATTN_FLOPS)
    rows.add("c_tok", "FLOPs per token", "c_param + c_attn", "flops")


def _token_rows(rows: Rows, moe: bool) -> None:
    """Training tokens D, from an option, a budget or the Chinchilla ratio."""
    symbols = rows.symbols
    if "days_set" in symbols:
        rows.add("t_budget", "Time budget", "days_set · 24", "hours", "--days")
    elif "budget_set" in symbols:
        rows.add("t_budget", "Time budget", "budget_set / price", "hours", "--budget at the price")
    if "t_budget" in symbols:
        formula = "t_budget · 3600 · F_eff · 10^12"
        rows.add("C_budget", "Compute budget", formula, "flops", COMPUTE_ONLY)
    elif "C_set" in symbols:
        rows.add("C_budget", "Compute budget", "C_set", "flops", "--flops")
    if "C_budget" in symbols:
        rows.add("D", "Training tokens", "floor(C_budget / c_tok)", "count", "what the budget buys")
    elif "D_set" in symbols:
        rows.add("D", "Training tokens", "D_set", "count", "--tokens")
    else:
        if "R_set" in symbols:
            rows.add("R", "Tokens per active parameter", "R_set", "ratio", "--tokens-per-param")
        else:
            rows.add("R", "Tokens per active parameter", str(CHINCHILLA_RATIO), "ratio", CHINCHILLA)
        rows.add("D", "Training tokens", "R · P_active", "count")
    if "R" not in symbols:
        rows.add("D_per_N", "Tokens per active parameter", "D / P_active", "ratio")
    if moe:
        rows.add("D_per_N_all", "Tokens per parameter, all experts", "D / P_total", "ratio")


def _optimal_rows(rows: Rows) -> None:
    """The model size and tokens Chinchilla would pick for the same compute."""
    formula = f"floor(sqrt(C / (6 · {CHINCHILLA_RATIO})))"
    rows.add("N_opt", "Compute-optimal parameters", formula, "params", OPTIMAL)
    rows.add("D_opt", "Compute-optimal tokens", f"{CHINCHILLA_RATIO} · N_opt", "count", OPTIMAL)


def _time_rows(rows: Rows) -> None:
    """How long the FLOPs take on the hardware, and what that costs when it has a price."""
    rows.add("t_h", "Training time", "C / (F_eff · 10^12) / 3600", "hours", COMPUTE_ONLY)
    rows.add("t_d", "Training time in days", "t_h / 24", "days")
    rows.add("dev_h", "Device-hours", "t_h · n_dev", "hours")
    if "price" in rows.symbols:
        note = "--price-per-hour or the profile's price"
        rows.add("cost", "Cost, in the price's currency", "t_h · price", "money", note)


def training_rows(rows: Rows, model: Model) -> list[Row | Fact]:
    """The Training section: FLOPs per token, tokens D, total FLOPs, and time with hardware."""
    hardware = "n_dev" in rows.symbols
    _flops_per_token_rows(rows, model)
    if hardware:
        throughput = "n_dev · F_dev · mfu"
        rows.add("F_eff", "Achieved throughput, all devices", throughput, "tflops", "peak × MFU")
    _token_rows(rows, model.moe is not None)
    rows.add("C", "Training FLOPs", "c_tok · D", "flops")
    if any(symbol in rows.symbols for symbol in BUDGETS):
        _optimal_rows(rows)
    if hardware:
        _time_rows(rows)
    return rows.items
