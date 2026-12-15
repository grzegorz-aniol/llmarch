"""Model file: the architecture of one decoder-only Transformer, loaded and validated.

The schema is the dataclasses below, checked by `schema.build`; a field defaulting to None may be
absent, and whether it must be is checked with the other fields here. Nothing is clamped or
filled in: every problem is an error naming the field. The format is in docs/model-file.md.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from llm_arch_cli.schema import SchemaError, build

HF_REPO = r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*"


class ModelError(SchemaError):
    """A model file that does not describe a valid model; lists every problem found."""

    def __init__(self, problems: list[str], source: str = "model") -> None:
        super().__init__(problems, source)


def _min(value: int) -> dict[str, int]:
    return {"min": value}


@dataclass(frozen=True, slots=True)
class Mla:
    """Multi-head latent attention: K and V of every head come from one compressed latent."""

    q_lora_rank: int | None = field(metadata=_min(1))
    kv_lora_rank: int = field(metadata=_min(1))
    qk_nope_head_dim: int = field(metadata=_min(0))
    qk_rope_head_dim: int = field(metadata=_min(0))
    v_head_dim: int = field(metadata=_min(1))


@dataclass(frozen=True, slots=True)
class Moe:
    """Mixture of experts in some or all layers."""

    num_experts: int = field(metadata=_min(1))
    num_experts_per_tok: int = field(metadata=_min(1))
    moe_intermediate_size: int = field(metadata=_min(1))
    num_moe_layers: int = field(metadata=_min(1))
    n_shared_experts: int = field(metadata=_min(0))
    router_bias: bool
    shared_expert_intermediate_size: int | None = field(default=None, metadata=_min(1))


@dataclass(frozen=True, slots=True)
class SlidingWindow:
    """Attention limited to the last `window` tokens in some layers."""

    window: int = field(metadata=_min(1))
    num_layers: int = field(metadata=_min(1))


@dataclass(frozen=True, slots=True)
class ShortConv:
    """Gated short convolutions in place of attention in some layers (LFM2)."""

    num_layers: int = field(metadata=_min(1))
    kernel_size: int = field(metadata=_min(1))


@dataclass(frozen=True, slots=True)
class Mtp:
    """Multi-token prediction modules (DeepSeek-V3)."""

    num_nextn_predict_layers: int = field(metadata=_min(1))


@dataclass(frozen=True, slots=True)
class Reference:
    """The parameter count the Hugging Face Hub reports for the model's safetensors."""

    hf_repo: str = field(metadata={"pattern": HF_REPO, "pattern_hint": "organisation/name"})
    safetensors_params: int = field(metadata=_min(1))
    not_parameters: int = field(metadata=_min(0))
    note: str | None = None


@dataclass(frozen=True, slots=True)
class Model:
    """A decoder-only Transformer as the formulas see it."""

    name: str
    vocab_size: int = field(metadata=_min(1))
    hidden_size: int = field(metadata=_min(1))
    num_hidden_layers: int = field(metadata=_min(1))
    max_position_embeddings: int = field(metadata=_min(1))
    position_embedding: Literal["rope", "learned"]
    tie_word_embeddings: bool
    lm_head_bias: bool
    norm_type: Literal["rmsnorm", "layernorm", "layernorm_no_bias"]
    norms_per_layer: int = field(metadata=_min(0))
    num_attention_heads: int = field(metadata=_min(1))
    o_proj_bias: bool
    mlp_type: Literal["gated", "standard"]
    hidden_act: Literal["silu", "gelu", "relu"]
    # Standard attention only; absent with `mla`.
    num_key_value_heads: int | None = field(default=None, metadata=_min(1))
    head_dim: int | None = field(default=None, metadata=_min(1))
    qkv_bias: bool | None = None
    qk_norm: Literal["none", "per_head", "full"] | None = None
    # Dense MLP; absent when every layer is MoE.
    intermediate_size: int | None = field(default=None, metadata=_min(1))
    mlp_bias: bool | None = None
    mla: Mla | None = None
    moe: Moe | None = None
    sliding_window: SlidingWindow | None = None
    short_conv: ShortConv | None = None
    mtp: Mtp | None = None
    reference: Reference | None = None

    @property
    def attention_layers(self) -> int:
        return self.num_hidden_layers - (self.short_conv.num_layers if self.short_conv else 0)

    @property
    def dense_layers(self) -> int:
        return self.num_hidden_layers - (self.moe.num_moe_layers if self.moe else 0)


def _cross_checks(m: Model) -> list[str]:
    """Problems between fields: contradicting values, or a field the model cannot use."""
    problems: list[str] = []

    def require(name: str, value: object, reason: str) -> None:
        if value is None:
            problems.append(f"{name}: required {reason}")

    def forbid(name: str, value: object, reason: str) -> None:
        if value is not None:
            problems.append(f"{name}: not allowed {reason}")

    def at_most(name: str, value: int, limit_name: str, limit: int) -> bool:
        if value > limit:
            problems.append(f"{name} = {value}: more than {limit_name} = {limit}")
        return value <= limit

    standard = {
        "num_key_value_heads": m.num_key_value_heads,
        "head_dim": m.head_dim,
        "qkv_bias": m.qkv_bias,
        "qk_norm": m.qk_norm,
    }
    for name, value in standard.items():
        if m.mla:
            forbid(name, value, "with mla, which defines K and V through its latent")
        else:
            require(name, value, "without an mla section")
    n_q, n_kv = m.num_attention_heads, m.num_key_value_heads
    if n_kv and at_most("num_key_value_heads", n_kv, "num_attention_heads", n_q) and n_q % n_kv:
        problems.append(
            f"num_attention_heads = {n_q}: not a multiple of num_key_value_heads = {n_kv}"
        )
    if m.mla and m.mla.qk_nope_head_dim + m.mla.qk_rope_head_dim == 0:
        problems.append("mla.qk_nope_head_dim + mla.qk_rope_head_dim: must be at least 1")

    layers = m.num_hidden_layers
    moe_layers_ok = True
    if m.moe:
        at_most(
            "moe.num_experts_per_tok",
            m.moe.num_experts_per_tok,
            "moe.num_experts",
            m.moe.num_experts,
        )
        moe_layers_ok = at_most(
            "moe.num_moe_layers", m.moe.num_moe_layers, "num_hidden_layers", layers
        )
        shared = m.moe.shared_expert_intermediate_size
        if m.moe.n_shared_experts:
            require("moe.shared_expert_intermediate_size", shared, "when n_shared_experts > 0")
        else:
            forbid("moe.shared_expert_intermediate_size", shared, "when n_shared_experts = 0")
    if moe_layers_ok:
        for name, value in {
            "intermediate_size": m.intermediate_size,
            "mlp_bias": m.mlp_bias,
        }.items():
            if m.dense_layers > 0:
                require(name, value, "when some layers have a dense MLP")
            else:
                forbid(name, value, "when every layer is MoE")

    if m.short_conv and m.short_conv.num_layers >= layers:
        problems.append(
            f"short_conv.num_layers = {m.short_conv.num_layers}: must leave at least one "
            f"attention layer of num_hidden_layers = {layers}"
        )
    elif m.sliding_window:
        at_most(
            "sliding_window.num_layers",
            m.sliding_window.num_layers,
            "the attention layers",
            m.attention_layers,
        )
    if m.sliding_window and m.sliding_window.window >= m.max_position_embeddings:
        problems.append(
            f"sliding_window.window = {m.sliding_window.window}: not below "
            f"max_position_embeddings = {m.max_position_embeddings}, so it never applies; "
            "remove the section"
        )
    if m.reference:
        if m.reference.not_parameters:
            at_most(
                "reference.not_parameters",
                m.reference.not_parameters,
                "reference.safetensors_params",
                m.reference.safetensors_params,
            )
            require("reference.note", m.reference.note, "to explain not_parameters > 0")
        else:
            forbid("reference.note", m.reference.note, "when not_parameters = 0")
    return problems


def parse_model(data: object, source: str = "model") -> Model:
    """Validate a decoded model file and return the model.

    Raises:
        ModelError: Listing every missing, unknown, mistyped, out-of-range or contradicting field.
    """
    problems: list[str] = []
    model = build(Model, data, problems)
    if model is not None:
        problems = _cross_checks(model)
    if problems or model is None:
        raise ModelError(problems, source)
    return model


def model_from_json(text: str, source: str) -> Model:
    """Decode and validate the JSON text of a model file; `source` names it in errors.

    Raises:
        ModelError: When the text is not JSON or does not describe a valid model.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ModelError([f"not valid JSON: {error}"], source) from error
    return parse_model(data, source)


def load_model(path: Path) -> Model:
    """Read and validate a model file.

    Raises:
        ModelError: When the file is not JSON or does not describe a valid model.
        OSError: When the file cannot be read.
    """
    return model_from_json(path.read_text(encoding="utf-8"), str(path))
