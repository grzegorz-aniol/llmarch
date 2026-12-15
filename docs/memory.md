---
related: ["README.md", "cli.md", "training.md", "architecture.md"]
---

# Memory estimate

[Documentation index](README.md)

Owner of: the memory sections and every assumption in them. Code: `src/llm_arch_cli/memory.py`.
Ported from the web calculator's `inference` in `js/engine.js`.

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
| Weights `M_w_inf` | `P_total · w_bits / 8`; `(P_total − P_mtp) · …` with MTP | all experts resident; quantization scales not counted |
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
