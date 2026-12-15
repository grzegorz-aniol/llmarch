"""Architecture facts and parameter count of a model, as rows with formulas.

Formulas come from the llm-arch web calculator (js/engine.js). A component the model does not have
gets no row, so totals list only the terms that exist.
"""

from dataclasses import dataclass

from llm_arch_cli.expr import Number, format_number
from llm_arch_cli.model import Model
from llm_arch_cli.rows import Fact, Row, Rows

GLU_NAMES = {"silu": "SwiGLU", "gelu": "GeGLU", "relu": "ReGLU"}
ACT_NAMES = {"silu": "SiLU", "gelu": "GELU", "relu": "ReLU"}
NORM_NAMES = {"rmsnorm": "RMSNorm", "layernorm": "LayerNorm", "layernorm_no_bias": "LayerNorm"}


@dataclass(frozen=True, slots=True)
class ModelRows:
    """Rows describing a model, and every symbol they define, for the sections that follow."""

    properties: list[Row | Fact]
    parameters: list[Row | Fact]
    symbols: dict[str, Number]

    def value(self, id: str) -> Number:
        """The value of a numeric row, by its id."""
        return self.symbols[id]


def model_symbols(m: Model) -> dict[str, Number]:
    """The model's fields under the symbols the formulas use; absent features define none."""
    s: dict[str, Number] = {
        "V": m.vocab_size,
        "d": m.hidden_size,
        "L": m.num_hidden_layers,
        "P": m.max_position_embeddings,
        "n_q": m.num_attention_heads,
        "N_norm": m.norms_per_layer,
    }
    if m.mla:
        if m.mla.q_lora_rank is not None:
            s["q_lora"] = m.mla.q_lora_rank
        s |= {
            "kv_lora": m.mla.kv_lora_rank,
            "d_nope": m.mla.qk_nope_head_dim,
            "d_rope": m.mla.qk_rope_head_dim,
            "d_v": m.mla.v_head_dim,
        }
    else:
        assert m.num_key_value_heads is not None and m.head_dim is not None
        s |= {"n_kv": m.num_key_value_heads, "d_h": m.head_dim}
    if m.intermediate_size is not None:
        s["ff"] = m.intermediate_size
    if m.moe:
        s |= {
            "E": m.moe.num_experts,
            "k": m.moe.num_experts_per_tok,
            "ff_e": m.moe.moe_intermediate_size,
            "L_moe": m.moe.num_moe_layers,
            "S": m.moe.n_shared_experts,
        }
        if m.moe.shared_expert_intermediate_size is not None:
            s["ff_s"] = m.moe.shared_expert_intermediate_size
    if m.sliding_window:
        s |= {"W": m.sliding_window.window, "L_swa": m.sliding_window.num_layers}
    if m.short_conv:
        s |= {"L_conv": m.short_conv.num_layers, "k_conv": m.short_conv.kernel_size}
    if m.mtp:
        s["n_mtp"] = m.mtp.num_nextn_predict_layers
    if m.reference:
        s["P_hf"] = m.reference.safetensors_params
        if m.reference.not_parameters:
            s["P_extra"] = m.reference.not_parameters
    return s


def _matrices(m: Model) -> int:
    return 3 if m.mlp_type == "gated" else 2


def _norm_vectors(m: Model) -> int:
    return 2 if m.norm_type == "layernorm" else 1


def _mlp_name(m: Model) -> str:
    return (GLU_NAMES if m.mlp_type == "gated" else ACT_NAMES)[m.hidden_act]


def _properties(m: Model, r: Rows) -> None:
    if m.mla:
        attention = "MLA (multi-head latent)"
    elif m.num_key_value_heads == m.num_attention_heads:
        attention = "MHA (multi-head)"
    elif m.num_key_value_heads == 1:
        attention = "MQA (multi-query)"
    else:
        attention = "GQA (grouped-query)"
    rule = "mla section" if m.mla else "n_kv = n_q → MHA; n_kv = 1 → MQA; otherwise GQA"
    r.fact("attn_type", "Attention type", attention, rule)
    width = "n_q · (d_nope + d_rope)" if m.mla else "n_q · d_h"
    if not m.mla:
        r.add("q_per_kv", "Query heads per KV head", "n_q / n_kv", "ratio")
    r.add("attn_width", "Attention width (Q heads × head dim)", width, "count")
    r.add("attn_width_ratio", "Attention width / hidden size", f"{width} / d", "ratio")
    if not m.mla:
        r.add("kv_width", "K (or V) width", "n_kv · d_h", "count")

    r.add("L_att", "Attention layers", "L − L_conv" if m.short_conv else "L", "count")
    if m.sliding_window:
        r.add("L_full", "Full-attention layers", "L_att − L_swa", "count")
        r.fact(
            "sliding_window",
            "Sliding window",
            f"{format_number(m.sliding_window.window)} tokens in {m.sliding_window.num_layers} "
            f"of {m.num_hidden_layers} layers",
            "W, L_swa",
        )
    r.add("L_dense", "Dense MLP layers", "L − L_moe" if m.moe else "L", "count")
    if m.dense_layers:
        r.add("mlp_ratio", "Dense MLP expansion", "ff / d", "ratio")
    if m.moe:
        r.add("expert_ratio", "Expert MLP expansion", "ff_e / d", "ratio")
        r.add(
            "active_experts",
            "Active experts per token",
            "k / E · 100",
            "percent",
            f"{m.moe.num_experts_per_tok} of {m.moe.num_experts} routed experts",
        )

    matrices = "3 matrices (gate, up, down)" if m.mlp_type == "gated" else "2 matrices (up, down)"
    r.fact(
        "mlp_type", "MLP type", f"{_mlp_name(m)}: {m.mlp_type}, {matrices}", "mlp_type, hidden_act"
    )
    r.fact(
        "norms",
        "Norms",
        f"{m.norms_per_layer} per layer + 1 final, {NORM_NAMES[m.norm_type]}",
        "norms_per_layer, norm_type",
    )
    if not m.mla:
        qk = {"none": "no", "per_head": "yes, per head", "full": "yes, full projection"}
        r.fact("qk_norm", "QK-norm", qk[str(m.qk_norm)], "qk_norm")
    biases = [
        name
        for name, present in [
            ("Q/K/V", m.qkv_bias),
            ("output", m.o_proj_bias),
            ("MLP", m.mlp_bias),
            ("LM head", m.lm_head_bias),
        ]
        if present
    ]
    r.fact(
        "biases",
        "Linear biases",
        ", ".join(biases) or "none",
        "qkv_bias, o_proj_bias, mlp_bias, lm_head_bias",
    )
    positions = (
        "RoPE (no parameters)"
        if m.position_embedding == "rope"
        else f"learned, {format_number(m.max_position_embeddings)} positions"
    )
    r.fact("positions", "Positions", positions, "position_embedding")
    tied = "tied (one shared matrix)" if m.tie_word_embeddings else "separate matrices"
    r.fact("tied", "Embedding and LM head", tied, "tie_word_embeddings")


def _attention(m: Model) -> tuple[list[str], list[str]]:
    """Terms of one attention layer's parameters, with what each term is."""
    if m.mla:
        q = (
            "d · q_lora + q_lora + q_lora · n_q · (d_nope + d_rope)"
            if m.mla.q_lora_rank is not None
            else "d · n_q · (d_nope + d_rope)"
        )
        terms = [
            q,
            "d · (kv_lora + d_rope) + kv_lora",
            "kv_lora · n_q · (d_nope + d_v)",
            "n_q · d_v · d",
        ]
        notes = [
            "Q: down to q_lora, norm, up to the heads"
            if m.mla.q_lora_rank is not None
            else "Q projection",
            "KV latent and shared RoPE key, with its norm",
            "K and V of every head from the latent",
            "output projection",
        ]
    else:
        terms = ["d · n_q · d_h", "2 · d · n_kv · d_h", "n_q · d_h · d"]
        notes = ["Q projection", "K and V projections", "output projection"]
        if m.qkv_bias:
            terms.append("n_q · d_h + 2 · n_kv · d_h")
            notes.append("Q/K/V biases")
        if m.qk_norm == "per_head":
            terms.append("2 · d_h")
            notes.append("QK-norm weights (one per head dim, shared by heads)")
        elif m.qk_norm == "full":
            terms.append("n_q · d_h + n_kv · d_h")
            notes.append("QK-norm weights over full projections")
    if m.o_proj_bias:
        terms.append("d")
        notes.append("output bias")
    return terms, notes


def _parameters(m: Model, r: Rows) -> None:
    mats = _matrices(m)
    norm_vectors = _norm_vectors(m)
    total = ["P_emb"]
    r.add("P_emb", "Token embedding", "V · d", "params")
    if m.position_embedding == "learned":
        r.add("P_pos", "Position embedding", "P · d", "params", "a learned vector per position")
        total.append("P_pos")

    terms, notes = _attention(m)
    r.add("P_attn", "Attention, one layer", " + ".join(terms), "params", "; ".join(notes))
    if m.short_conv:
        r.add(
            "P_conv",
            "Short conv, one layer",
            "4 · d · d + d · k_conv",
            "params",
            "in_proj (d → 3d), depthwise conv (k_conv per channel), out_proj (d → d)",
        )
    if m.dense_layers:
        bias = (" + 2 · ff + d" if mats == 3 else " + ff + d") if m.mlp_bias else ""
        what = "gate, up and down matrices" if mats == 3 else "up and down matrices"
        note = f"{what} with biases" if m.mlp_bias else what
        r.add("P_mlp", "Dense MLP, one layer", f"{mats} · d · ff{bias}", "params", note)
    if m.moe:
        moe = f"E · {mats} · d · ff_e + d · E"
        note = ["E experts + router (d · E)"]
        if m.moe.router_bias:
            moe += " + E"
            note.append("router bias (E)")
        if m.moe.n_shared_experts:
            moe += f" + S · {mats} · d · ff_s"
            note.append("shared experts")
        r.add("P_moe", "MoE MLP, one layer", moe, "params", " + ".join(note))
    norm_note = {
        "rmsnorm": "RMSNorm has a weight vector",
        "layernorm": "LayerNorm has a weight and a bias vector",
        "layernorm_no_bias": "LayerNorm without bias has a weight vector",
    }[m.norm_type]
    per_norm = "" if norm_vectors == 1 else "2 · "
    r.add("P_norm", "Norms, one layer", f"N_norm · {per_norm}d", "params", norm_note)

    r.add("P_attn_all", "Attention, all layers", "L_att · P_attn", "params")
    total.append("P_attn_all")
    if m.short_conv:
        r.add("P_conv_all", "Short conv, all layers", "L_conv · P_conv", "params")
        total.append("P_conv_all")
    if m.dense_layers:
        r.add("P_mlp_all", "Dense MLP, all layers", "L_dense · P_mlp", "params")
        total.append("P_mlp_all")
    if m.moe:
        r.add("P_moe_all", "MoE MLP, all layers", "L_moe · P_moe", "params")
        total.append("P_moe_all")
    r.add("P_norm_all", "Norms, all layers + final", f"L · P_norm + {per_norm}d", "params")
    total.append("P_norm_all")

    head = [
        t for t, present in [("V · d", not m.tie_word_embeddings), ("V", m.lm_head_bias)] if present
    ]
    head_note = "tied: reuses the token embedding matrix" if m.tie_word_embeddings else None
    if m.lm_head_bias:
        head_note = f"{head_note}; a bias of V values" if head_note else "matrix and bias"
    r.add("P_head", "LM head", " + ".join(head) or "0", "params", head_note)
    total.append("P_head")
    if m.mtp:
        block = "P_moe" if m.moe else "P_mlp"
        r.add(
            "P_mtp",
            "MTP modules",
            f"n_mtp · (P_attn + {block} + P_norm + 2 · d · d + {3 * norm_vectors} · d + 2 · V · d)",
            "params",
            "each: one block, a 2d → d projection, three norms, "
            "and its own copies of the embedding and LM head",
        )
        total.append("P_mtp")

    r.add("P_total", "Total parameters", " + ".join(total), "params")
    embeddings = " − ".join(t for t in ["P_emb", "P_pos", "P_head"] if t in total)
    r.add("P_nonemb", "Non-embedding parameters", f"P_total − {embeddings}", "params")
    r.add("emb_share", "Embedding + LM head share", "(P_emb + P_head) / P_total · 100", "percent")
    active = "P_total − P_mtp" if m.mtp else "P_total"
    without_mtp = ", without the MTP modules" if m.mtp else ""
    if m.moe:
        r.add(
            "P_active",
            "Active parameters per token",
            f"{active} − L_moe · (E − k) · {mats} · d · ff_e",
            "params",
            f"all experts minus the ones not routed to{without_mtp}",
        )
    else:
        r.add(
            "P_active",
            "Active parameters per token",
            active,
            "params",
            f"dense: every parameter is active{without_mtp}",
        )
    r.add("active_share", "Active share", "P_active / P_total · 100", "percent")
    if m.reference:
        source = f"Hugging Face safetensors count of {m.reference.hf_repo}"
        if m.reference.not_parameters:
            formula, note = "P_hf − P_extra", f"{source}, minus {m.reference.note}"
        else:
            formula, note = "P_hf", source
        r.add("P_ref", "Reference parameter count", formula, "params", note)
        r.add("ref_diff", "Difference vs reference", "P_total − P_ref", "params")


def model_rows(model: Model) -> ModelRows:
    """Facts and parameter rows of a model, with the symbols they define."""
    symbols = model_symbols(model)
    properties = Rows(symbols)
    _properties(model, properties)
    parameters = Rows(symbols)
    _parameters(model, parameters)
    return ModelRows(properties.items, parameters.items, symbols)
