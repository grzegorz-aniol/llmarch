---
related: ["README.md", "model-file.md", "training.md", "memory.md", "testing.md"]
---

# Formulas

[Documentation index](README.md)

Owner of: the parameter-count formulas, and the map of where every other formula lives. Code:
`src/llm_arch_cli/params.py`. Symbols are the model file's, listed with their keys in
[model file](model-file.md#top-level-fields). `--explain` prints each formula with its numbers.

## Where each formula lives

| Formulas | Owner |
| --- | --- |
| Parameter counts, per component and in total | this document |
| Training FLOPs, tokens, budgets, compute-optimal size, time, cost | [training estimate](training.md) |
| Inference memory, training memory on one GPU and per device | [memory estimate](memory.md) |
| Hardware values (`n_dev`, `F_dev`, `mfu`, `price`, `mem_gb`) | [hardware profile](hardware-profile.md) |

**Rule:** a formula is written down once, in its owner; others link to it. The code is the
source of truth, and the tests that compare it with outside counts keep the documents honest.

## Parameters per layer

| Row | Formula |
| --- | --- |
| Token embedding `P_emb` | `V · d` |
| Position embedding `P_pos` | `P · d`, only with learned positions |
| Attention `P_attn` | `d · n_q · d_h` (Q) `+ 2 · d · n_kv · d_h` (K, V) `+ n_q · d_h · d` (output), plus the terms below |
| MLA attention `P_attn` | Q: `d · n_q · (d_nope + d_rope)`, or through a bottleneck `d · q_lora + q_lora + q_lora · n_q · (d_nope + d_rope)`; KV latent `d · (kv_lora + d_rope) + kv_lora`; K and V `kv_lora · n_q · (d_nope + d_v)`; output `n_q · d_v · d` |
| Short conv `P_conv` | `4 · d · d + d · k_conv`: in_proj (d → 3d), depthwise conv, out_proj |
| Dense MLP `P_mlp` | gated: `3 · d · ff`; standard: `2 · d · ff`; biases `+ 2 · ff + d` or `+ ff + d` |
| MoE MLP `P_moe` | `E · m · d · ff_e + d · E` (experts and router, `m` = 3 gated or 2), `+ E` router bias, `+ S · m · d · ff_s` shared experts |
| Norms `P_norm` | `N_norm · d` (RMSNorm, LayerNorm without bias), `N_norm · 2 · d` (LayerNorm) |

Attention terms that depend on the model: Q/K/V biases `n_q · d_h + 2 · n_kv · d_h`; QK-norm
`2 · d_h` per head-dim (shared by heads) or `n_q · d_h + n_kv · d_h` over full projections; an
output bias `d`.

## Totals

| Row | Formula |
| --- | --- |
| Per component, all layers | `L_att · P_attn`, `L_conv · P_conv`, `L_dense · P_mlp`, `L_moe · P_moe`, norms `L · P_norm` plus the final norm |
| LM head `P_head` | `V · d` untied, `0` tied, `+ V` with a bias |
| MTP modules `P_mtp` | `n_mtp · (P_attn + P_moe or P_mlp + P_norm + 2 · d · d + 3 norms + 2 · V · d)`: one block, a `2d → d` projection, three norms, own embedding and head copies |
| Total `P_total` | the sum of the components present |
| Non-embedding `P_nonemb` | `P_total − P_emb − P_pos − P_head` |
| Active per token `P_active` | `P_total`; MoE: `− L_moe · (E − k) · m · d · ff_e`; MTP modules left out |
| Reference `P_ref` | the Hub's safetensors count `P_hf`, minus stored non-parameters `P_extra` |

Layer counts come from the model: `L_att = L − L_conv`, `L_dense = L − L_moe`,
`L_full = L_att − L_swa`.

These formulas are checked against real models: every preset's total against its Hub count
([testing](testing.md#layers)), and each family the importer knows against real configs
([Hugging Face import](hf-import.md)).

## Sources

- Ported from the web calculator's `js/engine.js` (`parameters`), with the same formula strings.
- MTP modules: DeepSeek-V3 technical report, section 2.2 "Multi-Token Prediction".
- Verified, not derived: the Hub safetensors counts above, which every formula must reproduce.
