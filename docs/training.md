---
related: ["README.md", "cli.md", "hardware-profile.md", "architecture.md"]
---

# Training estimate

[Documentation index](README.md)

Owner of: how the Training section is built and every assumption in it (tokens, FLOPs, time,
cost). Code:
`src/llm_arch_cli/training.py`. A rough heuristic by design
([product](product.md)): each assumption is a row or a note beside the number it shapes.

**Decision:** the Training section appears when hardware or a training option (`--tokens`,
`--tokens-per-param`, `--seq-len`) is given. Tokens need no hardware; rows that do come only with it.

## Tokens

| Row | Formula | When |
| --- | --- | --- |
| Training tokens `D` | `D_set` | `--tokens` given (e.g. `15e12`) |
| Tokens per active parameter `R` | `R_set` | `--tokens-per-param` given |
| Tokens per active parameter `R` | `20` | neither: the Chinchilla compute-optimal ratio (Hoffmann et al. 2022), named in the row's note |
| Training tokens `D` | `R · P_active` | without `--tokens` |
| Tokens per active parameter | `D / P_active` | `--tokens` given: the ratio it implies |
| Tokens per parameter, all experts | `D / P_total` | MoE models |

**Decision:** the parameter count `N` in the ratio is `P_active`, the parameters used per token
(MTP modules excluded); for a dense model it equals the total. Chinchilla was fitted on dense
models, where the two are the same; for MoE, active parameters set the compute per token, and the
ratio to all parameters is shown beside it (DeepSeek-V3: 394 per active, 22 per parameter).

The options take one or the other, never both, and only a finite number above 0; option values
enter as the symbols `D_set` and `R_set` so the rows keep the ids `D` and `R` whatever their source.

## FLOPs

| Row | Formula |
| --- | --- |
| Training FLOPs, parameters `C_param` | `6 · P_active · D` |
| Sequence length `s` | `s_set`, from `--seq-len` |
| Equivalent length, sliding layers `s_swa` | `2 · min(s, W) − min(s, W)^2 / s` |
| Training FLOPs, attention scores `C_attn` | `3 · n_q · (d_qk + d_v) · (L_att · s) · D` |
| Training FLOPs `C` | `C_param + C_attn`, or `C_param` without `--seq-len` |

- **Parameters:** each parameter costs 2 FLOPs per token forward and 4 backward (Kaplan et al.
  2020). `P_active` includes the input embedding and learned positions, which are lookups that
  cost nothing, so with untied embeddings the term slightly overestimates (a tied embedding
  stands for the LM head's matrix product, which does cost). It leaves out the MTP modules,
  whose extra block per token it underestimates. The row's note says both.
- **Attention scores:** `QKᵀ` and `AV` multiply over the context, which a causal mask halves on
  average; ×3 for the backward pass. With `d_qk = d_v = d_h` this is Kaplan's
  `6 · L · s · n_q · d_h` per token (table 1); MLA uses `d_qk = d_nope + d_rope` and `d_v`.
  Sliding-window layers attend at most `W` tokens back: their mean context doubled, `s_swa`,
  replaces `s`, and `L_att · s` becomes `L_full · s + L_swa · s_swa`.

**Decision:** `--seq-len` is optional and never taken from the model. Without it the attention
row is left out and the total's note says so; the model's maximum context would overstate it
(Qwen3 8B at its 40 960 tokens: 74 % of the parameter term, while most of its pre-training ran at
4 096 tokens, where the term is 7 %).
A value above `max_position_embeddings` is an error.

FLOPs display as `1.9 × 10^24 FLOPs`; `--json` keeps the exact integer.

## Time and cost

Only with hardware ([hardware profile](hardware-profile.md)):

| Row | Formula | Display |
| --- | --- | --- |
| Achieved throughput, all devices `F_eff` | `n_dev · F_dev · mfu` | TFLOPS |
| Training time `t_h` | `C / (F_eff · 10^12) / 3600` | hours |
| Training time in days `t_d` | `t_h / 24` | days |
| Device-hours `dev_h` | `t_h · n_dev` | hours |
| Cost `cost` | `t_h · price`, only with a price | the price's currency |

Durations show three significant digits below 1 000, one decimal above. The time is compute only, as the row's note says: it assumes the run achieves `mfu` of the dense
BF16 peak throughout, with no restarts, evaluation or idle devices. `mfu` is the main lever and
the main uncertainty; the shipped profiles say where theirs comes from.
