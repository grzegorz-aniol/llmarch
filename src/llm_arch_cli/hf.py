"""Import of a Hugging Face config.json into a model file.

Family knowledge comes from the llm-arch web calculator (js/model.js). A value the config does not
give is filled only where Transformers derives it the same way for the family (checked against
Transformers 5.27); otherwise the import stops with an error naming the config key to supply with
`--set`. The result goes through the model file validation like any other model.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

from llm_arch_cli.model import Model, parse_model

# Families the model file cannot express: hybrid linear-attention or state-space layers,
# per-layer embeddings, MLA variants with extra modules.
UNSUPPORTED_TYPES = re.compile(
    r"(deepseek_v(?!2$|3$)\w*|kimi(?!_k2$)\w*|mamba\w*|falcon_mamba|falcon_h1|jamba|zamba\w*|bamba"
    r"|rwkv\w*|xlstm|nemotron_h|plamo2|qwen3_next|qwen3_5\w*|lfm(?!2$|2_moe$)\w*|recurrent_gemma"
    r"|gemma(?:3n|4)\w*|longcat\w*)"
)
STANDARD_MLP = {
    "gpt2", "gpt_neox", "opt", "gpt_bigcode", "gptj", "starcoder2", "codegen", "phi", "falcon",
}  # fmt: skip
GATED_MLP = {
    "llama", "mistral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "phi3", "olmo",
    "olmo2", "olmo3", "exaone4", "smollm3", "gemma", "gemma2", "gemma3", "gemma3_text", "granite",
    "granitemoehybrid", "cohere", "cohere2", "stablelm",
}  # fmt: skip
MLA_TYPES = {"deepseek_v2", "deepseek_v3", "kimi_k2"}
CONV_TYPES = {"lfm2", "lfm2_moe"}
KNOWN_TYPES = STANDARD_MLP | GATED_MLP | MLA_TYPES | CONV_TYPES

# Transformers config classes whose tie_word_embeddings defaults to true.
TIED_BY_DEFAULT = {
    "gpt2", "gpt_bigcode", "opt", "falcon", "starcoder2", "smollm3", "gemma", "gemma2", "gemma3",
    "gemma3_text", "cohere", "cohere2", "lfm2", "lfm2_moe",
}  # fmt: skip
# Families whose attention has no KV-head setting: every head has its own K and V.
MHA_ONLY = {"gpt2", "opt", "gpt_neox", "gptj", "codegen"}
# Config classes that set a missing num_key_value_heads to num_attention_heads; the others
# have a fixed default, which a config should state.
KV_FROM_HEADS = {"llama", "phi3", "olmo", "olmo2", "olmo3", "granite", "cohere", "cohere2", "phi"}
# Config classes with a fixed head_dim default instead of hidden_size / num_attention_heads.
FIXED_HEAD_DIM = {"qwen3", "gemma", "gemma2", "gemma3", "gemma3_text"}
# The activation when the config names none, from each config class; it only names the MLP.
GELU_BY_DEFAULT = {
    "gpt2", "gpt_bigcode", "gptj", "codegen", "phi", "gpt_neox", "falcon", "starcoder2", "gemma",
    "gemma2", "gemma3", "gemma3_text",
}  # fmt: skip
ATTENTION_LAYER_TYPES = {"full_attention", "sliding_attention", "attention"}
MAX_TEXT = 120


class ConfigError(ValueError):
    """A config.json the importer cannot turn into a model; says what to fix."""


@dataclass(frozen=True, slots=True)
class Imported:
    """A model imported from config.json, its model file content, and what the import noticed."""

    model: Model
    data: dict[str, object]
    warnings: list[str]
    multimodal: bool


def unsupported_reason(model_type: str) -> str | None:
    """Why a family cannot be expressed as a model file, or None when it is not on the deny-list."""
    if not UNSUPPORTED_TYPES.fullmatch(model_type):
        return None
    if model_type.startswith("gemma"):
        return (
            f"{model_type}: this Gemma generation changes norms, attention scaling or embeddings "
            "in ways the model file cannot express yet"
        )
    if re.match(r"deepseek|kimi|longcat", model_type):
        return (
            f"{model_type}: this attention variant (extra modules on top of MLA, or linear "
            "attention) is not supported yet"
        )
    return (
        f"{model_type}: not a pure Transformer (hybrid, state-space, convolution or "
        "per-layer-embedding layers), not supported"
    )


def _clean_text(value: object, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    text = re.sub(r"[\x00-\x1f\x7f]", " ", value).strip()[:MAX_TEXT]
    return text or fallback


def _is_int(value: object) -> bool:
    # JSON true is a Python bool, which is an int subclass.
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: object) -> int:
    """The value if it is a positive integer, else 0, for optional counts in a config."""
    return value if _is_int(value) and value > 0 else 0


class _Config:
    """Reads keys of one config, raising errors that name the key and the `--set` to fix it."""

    def __init__(self, data: Mapping[str, object], prefix: str) -> None:
        self.data = data
        self.prefix = prefix

    def get(self, *keys: str) -> object:
        return next((self.data[k] for k in keys if self.data.get(k) is not None), None)

    def key_of(self, *keys: str) -> str:
        return next((k for k in keys if self.data.get(k) is not None), keys[0])

    def missing(self, key: str, hint: str = "<int>") -> ConfigError:
        path = f"{self.prefix}{key}"
        return ConfigError(f"config.json lacks {path}: add --set {path}={hint}")

    def int(self, *keys: str, minimum: int = 1) -> int:
        """The first of `keys` present, which must be an integer of at least `minimum`."""
        value = self.get(*keys)
        if value is None:
            raise self.missing(keys[0])
        if not _is_int(value) or value < minimum:
            path = f"{self.prefix}{self.key_of(*keys)}"
            raise ConfigError(
                f"config.json: {path} = {value!r} is not an integer ≥ {minimum}: "
                f"fix it with --set {path}=<int>"
            )
        return value

    def flag(self, key: str, default: bool = False) -> bool:
        value = self.data.get(key)
        return default if value is None else bool(value)


def _activation(c: _Config, model_type: str) -> str:
    keys = ("hidden_act", "hidden_activation", "activation_function", "activation")
    raw = c.get(*keys)
    if raw is None:
        return "gelu" if model_type in GELU_BY_DEFAULT else "silu"
    name = str(raw).lower()
    for act, pattern in (("gelu", "gelu"), ("relu", "relu"), ("silu", "silu|swish")):
        if re.search(pattern, name):
            return act
    path = f"{c.prefix}{c.key_of(*keys)}"
    raise ConfigError(
        f"config.json: {path} = {_clean_text(raw, '?')!r} is not SiLU, GELU or ReLU: "
        f"add --set {path}=silu|gelu|relu"
    )


def _layer_types(c: _Config, model_type: str) -> list[str] | None:
    types = c.get("layer_types")
    if not isinstance(types, list):
        return None
    allowed = ATTENTION_LAYER_TYPES | ({"conv"} if model_type in CONV_TYPES else set())
    hybrid = sorted({str(t) for t in types} - allowed)
    if hybrid:
        listed = _clean_text(", ".join(hybrid), "?")
        raise ConfigError(f"{model_type}: hybrid layers ({listed}) are not supported")
    return [str(t) for t in types]


def _family(raw: Mapping[str, object]) -> tuple[_Config, str, list[str]]:
    """The text model's config, its family, and the warnings about how it was found."""
    warnings: list[str] = []
    data = dict(raw)
    prefix = ""
    text_config = raw.get("text_config")
    if isinstance(text_config, dict):
        data = dict(text_config)
        if data.get("model_type") is None:
            data["model_type"] = raw.get("model_type")
        prefix = "text_config."
        warnings.append("Multimodal config: only the text model (text_config) is counted.")
    # Falcon before it joined Transformers: the same model under older names (7B, then 40B).
    if data.get("model_type") == "RefinedWebModel":
        data["model_type"] = "falcon"
    elif data.get("model_type") == "RefinedWeb":
        data |= {"model_type": "falcon", "new_decoder_architecture": True}
        data.setdefault("num_kv_heads", data.get("n_head_kv"))
    c = _Config(data, prefix)
    model_type = data.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise c.missing("model_type", "<family>")
    model_type = _clean_text(model_type, "?")
    if reason := unsupported_reason(model_type):
        raise ConfigError(reason)
    if model_type not in KNOWN_TYPES:
        families = ", ".join(sorted(KNOWN_TYPES))
        raise ConfigError(
            f"model_type {model_type!r} is not a family the importer knows. If the model is built "
            f"like one of them, add --set {prefix}model_type=<family>; known: {families}"
        )
    if c.get("kv_lora_rank") is not None and model_type not in MLA_TYPES:
        raise ConfigError(f"{model_type}: multi-head latent attention (MLA) is not supported here")
    return c, model_type, warnings


def import_config(raw: Mapping[str, object], name: str | None = None) -> Imported:
    """Turn a config.json into a model.

    Raises:
        ConfigError: For an unsupported or unknown family, or a value the config lacks or gets
            wrong; the message names the config key and the `--set` that fixes it.
        ModelError: When the imported values contradict each other.
    """
    c, mt, warnings = _family(raw)
    layer_types = _layer_types(c, mt)
    is_mla = mt in MLA_TYPES
    is_falcon = mt == "falcon"
    d = c.int("hidden_size", "n_embd", "d_model")
    layers = c.int("num_hidden_layers", "n_layer", "num_layers")
    n_q = c.int("num_attention_heads", "n_head")
    m: dict[str, object] = {
        "name": _clean_text(name or c.get("_name_or_path") or mt, mt),
        "vocab_size": c.int("vocab_size"),
        "hidden_size": d,
        "num_hidden_layers": layers,
    }

    positions = c.int("max_position_embeddings", "n_positions", "n_ctx")
    if mt == "opt":
        # OPT's learned position table has two extra rows (an offset of 2).
        positions += 2
        warnings.append(
            f"OPT: the learned position table has max_position_embeddings + 2 rows: {positions}."
        )
        proj = c.get("word_embed_proj_dim")
        if proj and proj != d:
            warnings.append("OPT: project_in / project_out (word_embed_proj_dim) are not counted.")
    m["max_position_embeddings"] = positions
    m["position_embedding"] = "learned" if mt in {"gpt2", "gpt_bigcode", "opt"} else "rope"
    if is_falcon and c.flag("alibi"):
        warnings.append("ALiBi positions are not modelled (no parameters): the facts say RoPE.")

    tie = c.get("tie_word_embeddings")
    if tie is None:
        tie = raw.get("tie_word_embeddings")  # a multimodal config may set it at the top only
    m["tie_word_embeddings"] = mt in TIED_BY_DEFAULT if tie is None else bool(tie)
    m["lm_head_bias"] = mt in {"gptj", "codegen", "phi"}

    block, qkv_bias, mlp_bias = _block(c, mt, warnings)
    m |= block
    m["num_attention_heads"] = n_q
    m["mlp_type"] = "standard" if mt in STANDARD_MLP else "gated"
    m["hidden_act"] = _activation(c, mt)

    if is_mla:
        q_lora = _positive_int(c.get("q_lora_rank"))
        m["mla"] = {
            "q_lora_rank": q_lora or None,
            "kv_lora_rank": c.int("kv_lora_rank"),
            "qk_nope_head_dim": c.int("qk_nope_head_dim", minimum=0),
            "qk_rope_head_dim": c.int("qk_rope_head_dim", minimum=0),
            "v_head_dim": c.int("v_head_dim"),
        }
    else:
        m |= _standard_attention(c, mt, d, n_q, qkv_bias, warnings)

    moe, dense_layers = _moe(c, mt, layers, warnings)
    if dense_layers > 0 or mt == "mixtral":
        ff = _intermediate_size(c, mt, d)
        if dense_layers > 0:
            m["intermediate_size"] = ff
            m["mlp_bias"] = mlp_bias
        if moe is not None and mt == "mixtral":
            moe["moe_intermediate_size"] = ff
    if moe is not None:
        m["moe"] = moe

    window = _sliding_window(c, mt, layers, positions, layer_types)
    if window:
        m["sliding_window"] = window
    if mt in CONV_TYPES:
        conv_layers = _conv_layers(c, layers, layer_types)
        if conv_layers:
            m["short_conv"] = {"num_layers": conv_layers, "kernel_size": c.int("conv_L_cache")}
        if c.flag("conv_bias"):
            warnings.append("Short-conv biases are not counted.")
    if is_mla and (n_mtp := _positive_int(c.get("num_nextn_predict_layers"))):
        m["mtp"] = {"num_nextn_predict_layers": n_mtp}
    model = parse_model(m, "imported config.json")
    return Imported(model, m, warnings, multimodal=c.prefix != "")


def _block(c: _Config, mt: str, warnings: list[str]) -> tuple[dict[str, object], bool, bool]:
    """Norms and biases of a layer: fields of the model file, then the Q/K/V and MLP biases."""
    is_falcon = mt == "falcon"
    is_gpt2 = mt in {"gpt2", "gpt_bigcode"}
    is_neox = mt == "gpt_neox"
    parallel = (
        mt in {"gptj", "codegen", "phi", "cohere", "cohere2"}
        or (is_neox and c.get("use_parallel_residual") is not False)
        or (is_falcon and c.get("parallel_attn") is not False)
        or (mt == "stablelm" and c.get("use_parallel_residual") is True)
    )
    layer_norm = (
        is_gpt2 or is_neox or is_falcon or mt in {"opt", "gptj", "codegen", "phi", "stablelm"}
    )
    norm_type = (
        "layernorm"
        if layer_norm
        else "layernorm_no_bias"
        if mt in {"cohere", "cohere2"}
        else "rmsnorm"
    )
    # A parallel block has one norm for both, except GPT-NeoX and Falcon's second design.
    own_norms = is_neox or (
        is_falcon
        and c.flag("new_decoder_architecture")
        and c.get("num_ln_in_parallel_attn") in (None, 2)
    )
    gemma4norms = mt in {"gemma2", "gemma3", "gemma3_text"}
    norms = 4 if gemma4norms else 1 if parallel and not own_norms else 2
    if mt == "olmo":
        warnings.append(
            "The norms of the first OLMo have no weights; the model file has no such norm, so "
            "the count is slightly too high."
        )
    qkv_bias = o_bias = c.flag("attention_bias")
    mlp_bias = c.flag("mlp_bias")
    if mt in {"qwen2", "qwen2_moe"}:
        qkv_bias, o_bias = True, False
    if mt in {"gptj", "codegen"}:
        mlp_bias = True
    if is_falcon:
        qkv_bias = o_bias = mlp_bias = c.flag("bias")
    if mt == "stablelm":
        qkv_bias, o_bias = c.flag("use_qkv_bias"), False
    if is_gpt2 or is_neox or mt == "phi" or (mt == "opt" and c.get("enable_bias") is not False):
        qkv_bias = o_bias = mlp_bias = True
    if is_neox and c.get("attention_bias") is False:
        qkv_bias = o_bias = False
    fields = {"norm_type": norm_type, "norms_per_layer": norms, "o_proj_bias": o_bias}
    return fields, qkv_bias, mlp_bias


def _standard_attention(
    c: _Config, mt: str, d: int, n_q: int, qkv_bias: bool, warnings: list[str]
) -> dict[str, object]:
    if mt == "gpt_bigcode":
        n_kv = 1 if c.get("multi_query") is not False else n_q
    elif mt == "falcon":
        if c.get("multi_query") is not False and not c.flag("new_decoder_architecture"):
            n_kv = 1
        elif c.get("num_kv_heads", "num_key_value_heads") is None:
            n_kv = n_q
        else:
            n_kv = c.int("num_kv_heads", "num_key_value_heads")
    elif mt in MHA_ONLY:
        n_kv = n_q
    elif c.get("num_key_value_heads", "num_kv_heads") is None and mt in KV_FROM_HEADS:
        n_kv = n_q
    else:
        n_kv = c.int("num_key_value_heads", "num_kv_heads")

    if c.get("head_dim") is not None or mt in FIXED_HEAD_DIM:
        head_dim = c.int("head_dim")
    elif d % n_q:
        raise ConfigError(
            f"config.json: hidden_size = {d} is not a multiple of num_attention_heads = {n_q}, "
            f"so the head size is unclear: add --set {c.prefix}head_dim=<int>"
        )
    else:
        head_dim = d // n_q

    qk_norm = "none"
    if mt in {"qwen3", "qwen3_moe", "gemma3", "gemma3_text", "exaone4"} or mt in CONV_TYPES:
        qk_norm = "per_head"
    if mt in {"olmo2", "olmo3"}:
        qk_norm = "full"
    # One norm per head, each with its own weights: as many weights as a norm over the projection.
    if (mt == "stablelm" and c.flag("qk_layernorm")) or (
        mt in {"cohere", "cohere2"} and c.flag("use_qk_norm")
    ):
        qk_norm = "full"
    if mt == "phi" and c.flag("qk_layernorm"):
        warnings.append("QK-norm (qk_layernorm) is not counted.")
    return {
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "qkv_bias": qkv_bias,
        "qk_norm": qk_norm,
    }


def _intermediate_size(c: _Config, mt: str, d: int) -> int:
    """Width of the dense MLP, from wherever the family keeps it."""
    if mt == "granitemoehybrid" and not c.get("num_local_experts"):
        return c.int("shared_intermediate_size")
    # These families compute 4 · d themselves when the key is absent.
    if mt == "falcon":
        return c.int("ffn_hidden_size") if c.get("ffn_hidden_size") is not None else 4 * d
    if mt in {"gptj", "codegen", "gpt2", "gpt_bigcode"}:
        return c.int("n_inner") if c.get("n_inner") is not None else 4 * d
    if mt == "opt":
        return c.int("ffn_dim")
    if mt == "lfm2" and c.get("block_ff_dim") is not None:
        # LFM2 derives its MLP width: 2/3 of block_ff_dim, times a multiplier, rounded up.
        ff = c.int("block_ff_dim")
        if c.flag("block_auto_adjust_ff_dim"):
            ff = 2 * ff // 3
            multiplier = c.get("block_ffn_dim_multiplier")
            if isinstance(multiplier, int | float) and not isinstance(multiplier, bool):
                ff = math.floor(multiplier * ff)
            step = _positive_int(c.get("block_multiple_of")) or 1
            ff = step * -(-ff // step)
        return ff
    return c.int("intermediate_size")


def _moe(
    c: _Config, mt: str, layers: int, warnings: list[str]
) -> tuple[dict[str, object] | None, int]:
    """The moe section (None for a dense model) and the number of dense-MLP layers."""
    experts = c.get("num_local_experts", "num_experts", "n_routed_experts")
    if not experts:
        return None, layers
    expert_key = c.key_of("num_local_experts", "num_experts", "n_routed_experts")
    num_experts = c.int(expert_key)
    top_k = c.int("num_experts_per_tok", "top_k")
    shared, shared_size, router_bias = 0, None, False
    if mt in MLA_TYPES:
        # The first first_k_dense_replace layers are dense; after them every
        # moe_layer_freq-th layer is MoE.
        expert_size = c.int("moe_intermediate_size")
        first = min(layers, _positive_int(c.get("first_k_dense_replace")))
        freq = _positive_int(c.get("moe_layer_freq")) or 1
        moe_layers = (layers - 1) // freq - -(-first // freq) + 1 if layers > first else 0
        shared = _positive_int(c.get("n_shared_experts"))
        shared_size = expert_size if shared else None
        # noaux_tc routing keeps a per-expert score bias as a parameter (e_score_correction_bias).
        router_bias = c.get("topk_method") == "noaux_tc"
    elif mt == "lfm2_moe":
        expert_size = c.int("moe_intermediate_size")
        moe_layers = layers - min(layers, _positive_int(c.get("num_dense_layers")))
    elif mt == "mixtral":
        expert_size = 0  # the experts are intermediate_size wide, set by the caller
        moe_layers = layers
    else:
        expert_size = c.int("moe_intermediate_size")
        step = _positive_int(c.get("decoder_sparse_step")) or 1
        only_dense = c.get("mlp_only_layers")
        listed = only_dense if isinstance(only_dense, list) else []
        dense = {i for i in listed if _is_int(i) and 0 <= i < layers and (i + 1) % step == 0}
        moe_layers = layers // step - len(dense)
    if c.get("shared_expert_intermediate_size"):
        shared, shared_size = 1, c.int("shared_expert_intermediate_size")
        warnings.append(
            "The sigmoid gate on the shared expert (d values per MoE layer) is not counted."
        )
    if c.flag("router_bias") or mt == "gpt_oss":
        warnings.append("Router and expert biases are not counted.")
    if moe_layers == 0:
        warnings.append(f"{expert_key} = {num_experts}, but no layer is MoE: imported as dense.")
        return None, layers
    moe: dict[str, object] = {
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": expert_size,
        "num_moe_layers": moe_layers,
        "n_shared_experts": shared,
    }
    if shared_size is not None:
        moe["shared_expert_intermediate_size"] = shared_size
    moe["router_bias"] = router_bias
    return moe, layers - moe_layers


def _sliding_window(
    c: _Config, mt: str, layers: int, positions: int, layer_types: list[str] | None
) -> dict[str, int] | None:
    window = _positive_int(c.get("sliding_window"))
    if not window or window >= positions:
        return None
    # A pattern is a period (6: every 6th layer is global) or a string such as "LLLG".
    pattern = c.get("sliding_window_pattern")
    period = len(pattern) if isinstance(pattern, str) else _positive_int(pattern)
    if layer_types is not None:
        swa = layer_types.count("sliding_attention")
    elif pattern or mt == "cohere2":
        swa = layers - layers // (period or 4)
    elif mt.startswith("qwen2") and c.get("max_window_layers") is not None:
        # Qwen2: layers from max_window_layers on use the window, and only with use_sliding_window.
        start = _positive_int(c.get("max_window_layers"))
        swa = max(0, layers - start) if c.flag("use_sliding_window") else 0
    elif mt == "gemma2":
        swa = -(-layers // 2)
    elif c.get("use_sliding_window") is not False:
        swa = layers
    else:
        swa = 0
    return {"window": window, "num_layers": swa} if swa else None


def _conv_layers(c: _Config, layers: int, layer_types: list[str] | None) -> int:
    if layer_types is not None:
        return layer_types.count("conv")
    attention = c.get("full_attn_idxs")
    if isinstance(attention, list):
        valid = {i for i in attention if _is_int(i) and 0 <= i < layers}
        return layers - len(valid)
    raise c.missing("layer_types", "<list>")
