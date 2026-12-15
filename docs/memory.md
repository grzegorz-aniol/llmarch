---
related: ["README.md", "cli.md", "training.md", "architecture.md"]
---

# Memory estimate

[Documentation index](README.md)

Owner of: the memory sections and every assumption in them. Code: `src/llm_arch_cli/memory.py`
(inference), `src/llm_arch_cli/training_memory.py` (training rows) and
`src/llm_arch_cli/training_memory_options.py` (training choices). Ported from the web
calculator's `inference` and `training` in `js/engine.js`; `tests/test_training_memory.py` pins
five scenarios to the web engine's results.

## Inference memory

Appears with `--context`; `--batch`, `--weight-bits` and `--kv-bits` without `--context` are an
error naming it. Every option enters as its own symbol (`T_set`, `B_set`, `w_bits_set`,
`kv_bits_set`) and a row names it, or states its default.

| Row | Formula | Note |
| --- | --- | --- |
| Context `T` | `T_set` | 1 to `max_position_embeddings` |
| Batch `B` | `B_set`, or `1` | default: one sequence |
| Bits per weight `w_bits` | `w_bits_set`, or `16` | default BF16; e.g. 4.5 for a 4-bit quant with its scales |
| Bits per cached value `kv_bits` | `kv_bits_set`, or `16` | default BF16 |
| Weights `M_w_inf` | `P_total · w_bits / 8`; `(P_total − P_mtp) · …` with MTP | all experts resident; quantization scales count only as far as `w_bits` includes them |
| KV values per token, one layer `kv_w` | `2 · n_kv · d_h`; MLA: `kv_lora + d_rope` | |
| KV cache per token `kv_tok` | `L_att · kv_w · kv_bits / 8` | Qwen3 8B in BF16: 147 456 B |
| KV cache `M_kv` | `kv_tok · T · B`; sliding window: `kv_w · kv_bits / 8 · B · (L_full · T + L_swa · min(T, W))` | |
| Short-conv state `M_state` | `L_conv · d · k_conv · kv_bits / 8 · B` | only with short-conv layers; does not grow with `T` |
| Weights and caches `M_inf` | `M_w_inf + M_kv (+ M_state)` | activations, runtime buffers and overhead not included |

**Decision:** an MLA model caches its compressed latent and the shared RoPE key per token, as
vLLM, SGLang and llama.cpp do, not the full K and V that Hugging Face Transformers keeps; the
row's note says so.

**Decision:** MTP modules are not counted in the weights: llama.cpp drops them, and vLLM loads
them only for speculative decoding.

Sizes display in bytes with a binary figure from 1 KiB on (`147 456 B  ≈ 144 KiB`).

## Training memory, one GPU

Appears when any of its options is given, and needs `--seq-len` (which also brings the Training
section; the two share the row `s`). Every choice is an option; a default is named in the row's
rule or note (`--optimizer, default`).

| Option | Choices (default first) | What it sets |
| --- | --- | --- |
| `--method` | `full`, `lora`, `qlora` | what is trained and how the base is stored |
| `--precision` | `amp`, `fp32`, `bf16_master`, `bf16_pure` | bytes per weight `b_w`, gradient `b_g`, master copy `b_m`, activation `b_a`, state `b_st`; full training only |
| `--optimizer` | `adamw`, `adamw8`, `lion`, `sgdm`, `sgd` | states per parameter `n_st`, and `b_st` for 8-bit AdamW |
| `--micro-batch` | 1 | sequences per step `b` |
| `--checkpointing` / `--no-checkpointing` | off | keep every layer's activations, or each layer's input and one layer's |
| `--attention` | `flash`, `eager` | FlashAttention keeps a log-sum-exp per head; eager keeps the `s × s` softmax |
| `--loss` | `standard`, `fused` | whether the full logits are materialized |
| `--lora-rank` | 16 | LoRA rank `r` (LoRA and QLoRA only) |
| `--lora-targets` | `all`, `attention`, `mlp` | which matrices get adapters (LoRA and QLoRA only) |
| `--double-quant` / `--no-double-quant` | on | NF4 block constants: 0.127 or 0.5 bits per weight (QLoRA only) |
| `--overhead` | 10 | framework overhead, percent of the subtotal |
| `--sharding` | `zero3`, `zero2`, `zero1`, `none` | how the model states split across devices (needs hardware) |

**Decision:** an option the chosen method does not use is an error naming it, never ignored
(`--lora-rank` without LoRA, `--double-quant` without QLoRA, `--precision` with LoRA).

| Row | Formula (full training) |
| --- | --- |
| Weights `M_w` | `P_total · b_w` |
| FP32 master weights `M_master` | `P_total · b_m`, only when `b_m > 0` |
| Gradients `M_g` | `P_total · b_g` |
| Optimizer states `M_opt` | `P_total · n_st · b_st` |
| Activations `A_layers` | `L_att · A_attn + L_conv · A_conv + L_dense · A_mlp + L_moe · A_moe`; with checkpointing `L · b_a · s · b · d` plus the largest mixer and MLP layer |
| Logits and loss `A_logits` | `s · b · V · (2 + 4 + 4)` (BF16), `s · b · V · (4 + 4)` (FP32), `0` fused |
| Framework overhead `M_ovh` | `M_sum · ovh / 100` |
| Training memory `M_train` | `M_sum + M_ovh`, no sharding and no offloading |

LoRA replaces the weights, gradients and states with a frozen BF16 base (`P_total · 2`) and
FP32 adapters (`P_train · (4 + 4 + n_st · b_st)`), where each adapted matrix `d_in × d_out` adds
`r · (d_in + d_out)` trainable parameters. QLoRA stores the linear weights inside the blocks
(`P_lin`) in NF4, `4 + q_c` bits, and the rest in BF16. MTP modules are not loaded (Hugging Face
Transformers skips them).

Activations per layer follow Korthikanti et al. 2022 without dropout, adapted: attention keeps the
norm input and output, Q, K, V and its output (MLA: the latents and every head's Q, K, V);
gated MLPs keep gate, up, activation and product; MoE copies each token to `k` experts and keeps
FP32 router probabilities; short convolutions keep `8 · d` values per token.

## Training memory per device

Appears with the Training memory section and hardware. Each device runs its own micro-batch,
so activations are per device; `--sharding` says which model states are divided by `n_dev`:

| Sharding | Split across devices |
| --- | --- |
| `zero3` (default) | weights, master copy, gradients, optimizer states, adapters (ZeRO-3, FSDP full shard) |
| `zero2` | master copy, gradients, optimizer states |
| `zero1` | master copy, optimizer states |
| `none` | nothing: plain data parallel |

**Decision:** `--sharding` defaults to `zero3`, the default of PyTorch FSDP (`FULL_SHARD`) and the
usual way to fine-tune on several GPUs; `none` gives plain data parallel.

`M_dev = (M_states_dev + A_layers + A_logits) · (1 + ovh / 100)`, with no offloading and no
tensor or pipeline parallelism. With `memory_gb_per_device` in the profile, the row "Share of
device memory" is `M_dev / (mem_gb · 10^9) · 100` (vendor GB are 10^9 bytes), a fact says
whether it fits, and a share above 100 % adds a warning under Notes.
