"""Memory estimates: what serving a model holds in memory.

Every size is a row in bytes from a formula; assumptions (bits per weight and per cached value,
what is left out) are rows or notes next to them.
"""

from dataclasses import dataclass

from llm_arch_cli.expr import Number
from llm_arch_cli.model import Model
from llm_arch_cli.options import OptionError, positive, whole_in_range
from llm_arch_cli.rows import Fact, Row, Rows

BF16 = ("16", "default: BF16")
MAX_BITS = 32
MAX_BATCH = 10**6


@dataclass(frozen=True, slots=True)
class InferenceOptions:
    context: int | None = None
    batch: int | None = None
    weight_bits: float | None = None
    kv_bits: float | None = None


def _bits(option: str, value: float) -> Number:
    bits = positive(option, value)
    if bits > MAX_BITS:
        raise OptionError(f"{option} {value:g}: must be at most {MAX_BITS}")
    return bits


def inference_symbols(options: InferenceOptions, context: int) -> dict[str, Number]:
    """The option values under their own symbols, which the rows then name.

    Raises:
        OptionError: Without --context, or for a value out of range.
    """
    if options.context is None:
        raise OptionError("the inference estimate needs --context, the tokens held per sequence")
    symbols: dict[str, Number] = {
        "T_set": whole_in_range("--context", options.context, 1, context, "the model's context")
    }
    if options.batch is not None:
        symbols["B_set"] = whole_in_range("--batch", options.batch, 1, MAX_BATCH)
    if options.weight_bits is not None:
        symbols["w_bits_set"] = _bits("--weight-bits", options.weight_bits)
    if options.kv_bits is not None:
        symbols["kv_bits_set"] = _bits("--kv-bits", options.kv_bits)
    return symbols


def _setting(rows: Rows, id: str, label: str, option: str, default: str, default_note: str) -> None:
    """A row that takes its option's value, or a stated default."""
    if f"{id}_set" in rows.symbols:
        rows.add(id, label, f"{id}_set", "count", option)
    else:
        rows.add(id, label, default, "count", default_note)


def _kv_rows(rows: Rows, model: Model) -> None:
    """The KV cache: values per token and layer, per token, and for the whole batch."""
    if model.mla:
        note = "the latent and the shared RoPE key, as vLLM, SGLang and llama.cpp cache them"
        rows.add("kv_w", "KV cache values per token, one layer", "kv_lora + d_rope", "count", note)
    else:
        note = "a key and a value per KV head"
        rows.add("kv_w", "KV cache values per token, one layer", "2 · n_kv · d_h", "count", note)
    note = "attention layers only" if model.short_conv else "every layer is an attention layer"
    rows.add("kv_tok", "KV cache per token", "L_att · kv_w · kv_bits / 8", "bytes", note)
    if model.sliding_window:
        formula = "kv_w · kv_bits / 8 · B · (L_full · T + L_swa · min(T, W))"
        note = "sliding-window layers keep at most W tokens"
        rows.add("M_kv", "KV cache", formula, "bytes", note)
    else:
        rows.add("M_kv", "KV cache", "kv_tok · T · B", "bytes")


def inference_rows(rows: Rows, model: Model) -> list[Row | Fact]:
    """The Inference memory section: weights, KV cache and short-conv state."""
    rows.add("T", "Context, tokens per sequence", "T_set", "count", "--context")
    _setting(rows, "B", "Batch, sequences", "--batch", "1", "default: one sequence")
    _setting(rows, "w_bits", "Bits per weight", "--weight-bits", *BF16)
    _setting(rows, "kv_bits", "Bits per cached value", "--kv-bits", *BF16)
    resident = "(P_total − P_mtp)" if model.mtp else "P_total"
    notes = ["all experts resident"] if model.moe else []
    if model.mtp:
        notes.append("MTP modules not loaded, as llama.cpp drops them")
    notes.append("quantization scales count only as far as w_bits includes them")
    rows.add("M_w_inf", "Weights", f"{resident} · w_bits / 8", "bytes", "; ".join(notes))
    _kv_rows(rows, model)
    if model.short_conv:
        note = "the last k_conv inputs per channel and sequence: does not grow with T"
        formula = "L_conv · d · k_conv · kv_bits / 8 · B"
        rows.add("M_state", "Short-conv state", formula, "bytes", note)
    parts = "M_w_inf + M_kv + M_state" if model.short_conv else "M_w_inf + M_kv"
    note = "activations, runtime buffers and framework overhead not included"
    rows.add("M_inf", "Weights and caches", parts, "bytes", note)
    return rows.items
