"""Training memory on one GPU: weights, gradients, optimizer states, activations, overhead.

A port of the web calculator's `training` in `js/engine.js`. The choices and the bytes they imply
are in `training_memory_options.py`. Activations follow Korthikanti et al. 2022 (without
dropout), adapted to GQA, MLA, gated MLPs, MoE and short convolutions.
"""

from llm_arch_cli.model import Model
from llm_arch_cli.rows import Fact, Row, Rows
from llm_arch_cli.training_memory_options import (
    ATTENTION,
    LOSSES,
    METHODS,
    OPTIMIZERS,
    PRECISIONS,
    SHARDING,
    Choices,
)

MTP_NOT_LOADED = "MTP modules not loaded (HF Transformers skips them)"
MODEL_STATES = ("M_w", "M_master", "M_g", "M_opt", "M_adapter")


def _choice_facts(rows: Rows, c: Choices) -> None:
    rows.fact("method", "Method", METHODS[c.method], c.rule("method", "--method"))
    if c.full:
        p = PRECISIONS[c.precision]
        rows.fact(
            "precision", "Precision", f"{p.label}: {p.note}", c.rule("precision", "--precision")
        )
    o = OPTIMIZERS[c.optimizer]
    rows.fact("optimizer", "Optimizer", f"{o.label}: {o.note}", c.rule("optimizer", "--optimizer"))
    rows.add(
        "b", "Micro-batch, sequences", "b_set", "count", c.rule("micro_batch", "--micro-batch")
    )


def _matrices(model: Model) -> int:
    return 3 if model.mlp_type == "gated" else 2


def _lora_terms(model: Model, targets: str) -> list[str]:
    """Rank-r adapters: each matrix d_in × d_out gets r · (d_in + d_out) parameters."""
    m = _matrices(model)
    terms = []
    if targets in ("all", "attention"):
        if model.mla:
            q = (
                "(d + q_lora) + (q_lora + n_q · (d_nope + d_rope))"
                if model.mla.q_lora_rank
                else "(d + n_q · (d_nope + d_rope))"
            )
            kv = "(d + kv_lora + d_rope) + (kv_lora + n_q · (d_nope + d_v)) + (n_q · d_v + d)"
            terms.append(f"L_att · r · ({q} + {kv})")
        else:
            terms.append("L_att · r · (4 · d + 2 · n_q · d_h + 2 · n_kv · d_h)")
        if model.short_conv:
            terms.append("L_conv · r · 6 · d")
    if targets in ("all", "mlp"):
        if model.dense_layers:
            terms.append(f"L_dense · r · {m} · (d + ff)")
        if model.moe:
            shared = f" + S · {m} · (d + ff_s)" if model.moe.n_shared_experts else ""
            terms.append(f"L_moe · r · (E · {m} · (d + ff_e){shared})")
    return terms


def _quantized_linear(model: Model) -> str:
    """Linear weights inside the blocks, which QLoRA stores in NF4."""
    m = _matrices(model)
    if model.mla:
        q = (
            "d · q_lora + q_lora · n_q · (d_nope + d_rope)"
            if model.mla.q_lora_rank
            else "d · n_q · (d_nope + d_rope)"
        )
        attention = f"{q} + d · (kv_lora + d_rope) + kv_lora · n_q · (d_nope + d_v) + n_q · d_v · d"
    else:
        attention = "2 · d · n_q · d_h + 2 · d · n_kv · d_h"
    terms = [f"L_att · ({attention})"]
    if model.dense_layers:
        terms.append(f"L_dense · {m} · d · ff")
    if model.short_conv:
        terms.append("L_conv · 4 · d · d")
    if model.moe:
        shared = f" + S · {m} · d · ff_s" if model.moe.n_shared_experts else ""
        terms.append(f"L_moe · (E · {m} · d · ff_e + d · E{shared})")
    return " + ".join(terms)


def _state_rows(rows: Rows, model: Model, c: Choices) -> None:
    """Weights, master copy, gradients, optimizer states, adapters."""
    served = "P_total − P_mtp" if model.mtp else "P_total"
    base = f"({served})" if model.mtp else served
    not_loaded = f"; {MTP_NOT_LOADED}" if model.mtp else ""
    optimizer = OPTIMIZERS[c.optimizer]
    if c.full:
        rows.add(
            "P_train",
            "Trainable parameters",
            served,
            "params",
            MTP_NOT_LOADED if model.mtp else None,
        )
        p = PRECISIONS[c.precision]
        rows.add("M_w", "Weights", f"{base} · b_w", "bytes", p.note)
        if p.b_m:
            rows.add(
                "M_master",
                "FP32 master weights",
                f"{base} · b_m",
                "bytes",
                "FP32 copy updated by the optimizer",
            )
        rows.add("M_g", "Gradients", f"{base} · b_g", "bytes")
        rows.add(
            "M_opt",
            "Optimizer states",
            f"{base} · n_st · b_st",
            "bytes",
            f"{optimizer.label}: {optimizer.note}",
        )
        return
    terms = _lora_terms(model, c.lora_targets)
    rows.add("r", "LoRA rank", "r_set", "count", c.rule("lora_rank", "--lora-rank"))
    rows.add(
        "P_train",
        "Trainable parameters (LoRA)",
        " + ".join(terms),
        "params",
        f"rank r on {c.lora_targets} matrices: each d_in × d_out gets r · (d_in + d_out)",
    )
    if c.method == "qlora":
        rows.add(
            "P_lin",
            "Quantized linear weights",
            _quantized_linear(model),
            "params",
            "linear layers inside the blocks; embedding, LM head and norms stay BF16",
        )
        dq = "with double quantization" if c.double_quant else "without double quantization"
        rows.add(
            "M_w",
            "Frozen base weights",
            f"P_lin · (4 + q_c) / 8 + ({served} − P_lin) · 2",
            "bytes",
            f"NF4: 4 bits + q_c bits of block constants {dq}; the rest BF16{not_loaded}",
        )
    else:
        rows.add(
            "M_w", "Frozen base weights", f"{base} · 2", "bytes", f"BF16, no gradients{not_loaded}"
        )
    rows.add(
        "M_adapter",
        "Adapter weights, gradients and states",
        "P_train · (4 + 4 + n_st · b_st)",
        "bytes",
        f"FP32 adapter weights and gradients, {optimizer.label} states",
    )


def _activation_rows(rows: Rows, model: Model, c: Choices) -> None:
    """Activations kept for the backward pass, per micro-batch."""
    kernel = ATTENTION[c.attention]
    if model.mla:
        q = "q_lora + " if model.mla.q_lora_rank else ""
        attention = (
            f"b_a · s · b · (2 · d + {q}kv_lora + d_rope + n_q · (2 · (d_nope + d_rope) + 2 · d_v))"
        )
        what = "norm input and output, the latents, Q, K and V of every head, attention output"
    else:
        attention = "b_a · s · b · (2 · d + (2 · n_q + 2 · n_kv) · d_h)"
        what = "norm input and output, Q, K, V and attention output"
    attention += " + 4 · b · n_q · s" if c.attention == "flash" else " + b_a · b · n_q · s · s"
    rows.fact("attention", "Attention kernel", kernel, c.rule("attention", "--attention"))
    rows.add("A_attn", "Activations: attention, one layer", attention, "bytes", what)
    per_layer = ["L_att · A_attn"]
    mixers = ["A_attn"]
    if model.short_conv:
        rows.add(
            "A_conv",
            "Activations: short conv, one layer",
            "b_a · s · b · 8 · d",
            "bytes",
            "norm input and output, in_proj output, gated input, conv and gated outputs",
        )
        per_layer.append("L_conv · A_conv")
        mixers.append("A_conv")
    mlps = []
    gated = model.mlp_type == "gated"
    if model.dense_layers:
        formula = "b_a · s · b · (2 · d + 4 · ff)" if gated else "b_a · s · b · (2 · d + 2 · ff)"
        note = (
            "norm input and output, gate, up, activation and product"
            if gated
            else "norm input and output, up and activation"
        )
        rows.add("A_mlp", "Activations: dense MLP, one layer", formula, "bytes", note)
        per_layer.append("L_dense · A_mlp")
        mlps.append("A_mlp")
    if model.moe:
        per = "4 · ff_e" if gated else "2 · ff_e"
        shared = f" + S · {4 if gated else 2} · ff_s" if model.moe.n_shared_experts else ""
        formula = f"b_a · s · b · (2 · d + k · (d + {per}){shared}) + 4 · s · b · E"
        rows.add(
            "A_moe",
            "Activations: MoE MLP, one layer",
            formula,
            "bytes",
            "each token copied to k experts; FP32 router probabilities",
        )
        per_layer.append("L_moe · A_moe")
        mlps.append("A_moe")
    rule = c.rule("checkpointing", "--checkpointing")
    if c.checkpointing:
        rows.fact(
            "checkpointing",
            "Gradient checkpointing",
            "on: each layer input is kept, one layer is recomputed at a time",
            rule,
        )

        def largest(names: list[str]) -> str:
            return names[0] if len(names) == 1 else f"max({', '.join(names)})"

        formula = f"L · b_a · s · b · d + {largest(mixers)} + {largest(mlps)}"
    else:
        rows.fact(
            "checkpointing",
            "Gradient checkpointing",
            "off: every layer keeps its activations",
            rule,
        )
        formula = " + ".join(per_layer)
    rows.add(
        "A_layers",
        "Activations: all layers",
        formula,
        "bytes",
        "after Korthikanti et al. 2022, without dropout",
    )
    rows.fact("loss", "Loss", LOSSES[c.loss], c.rule("loss", "--loss"))
    if c.loss == "fused":
        rows.add("A_logits", "Logits and loss", "0", "bytes", "approximation: chunks are small")
    elif rows.symbols["b_a"] == 4:
        rows.add(
            "A_logits",
            "Logits and loss",
            "s · b · V · (4 + 4)",
            "bytes",
            "FP32 logits and their gradient",
        )
    else:
        rows.add(
            "A_logits",
            "Logits and loss",
            "s · b · V · (2 + 4 + 4)",
            "bytes",
            "BF16 logits, FP32 copy for the loss, FP32 gradient",
        )


def training_memory_rows(rows: Rows, model: Model, choices: Choices) -> list[Row | Fact]:
    """The Training memory section: one GPU, no sharding and no offloading."""
    _choice_facts(rows, choices)
    _state_rows(rows, model, choices)
    _activation_rows(rows, model, choices)
    parts = [p for p in MODEL_STATES if p in rows.symbols]
    rows.add("M_sum", "Subtotal", " + ".join([*parts, "A_layers", "A_logits"]), "bytes")
    rule = choices.rule("overhead", "--overhead")
    rows.add("ovh", "Framework overhead share", "ovh_set", "percent", rule)
    note = "CUDA context, allocator fragmentation, temporary buffers"
    rows.add("M_ovh", "Framework overhead", "M_sum · ovh / 100", "bytes", note)
    rows.add(
        "M_train",
        "Training memory, one GPU",
        "M_sum + M_ovh",
        "bytes",
        "no sharding (ZeRO / FSDP) and no offloading",
    )
    return rows.items


def per_device_rows(rows: Rows, choices: Choices) -> list[Row | Fact]:
    """The Training memory per device section: the one-GPU memory, sharded across the devices."""
    what, split = SHARDING[choices.sharding]
    rows.fact("sharding", "Sharding", what, choices.rule("sharding", "--sharding"))
    parts = [p for p in MODEL_STATES if p in rows.symbols]
    whole = [p for p in parts if p not in split]
    shared = [p for p in parts if p in split]
    if shared:
        split_sum = shared[0] if len(shared) == 1 else f"({' + '.join(shared)})"
        whole.append(f"{split_sum} / n_dev")
    note = "weights, gradients and optimizer states"
    if "M_adapter" in parts:
        note += "; adapters are split only with zero3"
    rows.add("M_states_dev", "Model states per device", " + ".join(whole), "bytes", note)
    rows.add(
        "M_act_dev",
        "Activations per device",
        "A_layers + A_logits",
        "bytes",
        "each device runs its own micro-batch",
    )
    rows.add("M_dev_sum", "Subtotal per device", "M_states_dev + M_act_dev", "bytes")
    rows.add("M_dev_ovh", "Framework overhead per device", "M_dev_sum · ovh / 100", "bytes")
    rows.add(
        "M_dev",
        "Training memory per device",
        "M_dev_sum + M_dev_ovh",
        "bytes",
        "no offloading, no tensor or pipeline parallelism",
    )
    if "mem_gb" in rows.symbols:
        rows.add("fit", "Share of device memory", "M_dev / (mem_gb · 10^9) · 100", "percent")
        fits = rows.symbols["fit"] <= 100
        text = "yes" if fits else "no: more than the device holds"
        rows.fact("fits", "Fits on a device", text, "Share of device memory ≤ 100 %")
    return rows.items
