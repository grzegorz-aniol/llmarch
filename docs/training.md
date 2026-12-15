---
related: ["README.md", "cli.md", "hardware-profile.md", "architecture.md"]
---

# Training estimate

[Documentation index](README.md)

Owner of: how the Training section is built and every assumption in it (FLOPs, tokens, budgets,
time, cost). Code:
`src/llm_arch_cli/training.py`. A rough heuristic by design
([product](product.md)): each assumption is a row or a note beside the number it shapes.

**Decision:** the Training section appears when hardware or a training option (`--tokens`,
`--tokens-per-param`, `--flops`, `--days`, `--budget`, `--seq-len`) is given. Tokens need no hardware; rows that do come only with it.

The section works in this order: FLOPs per token, the tokens `D`, the total `C = c_tok · D`,
then with hardware the time. FLOPs come per token first so that a budget can be divided by them.

## FLOPs per token

| Row | Formula |
| --- | --- |
| FLOPs per token, parameters `c_param` | `6 · P_active` |
| Sequence length `s` | `s_set`, from `--seq-len` |
| Equivalent length, sliding layers `s_swa` | `2 · min(s, W) − min(s, W)^2 / s` |
| FLOPs per token, attention scores `c_attn` | `3 · n_q · (d_qk + d_v) · (L_att · s)` |
| FLOPs per token `c_tok` | `c_param + c_attn`, or `c_param` without `--seq-len` |
| Training FLOPs `C` | `c_tok · D` |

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

**Decision:** `c_param` uses `P_active` as printed, embeddings in and MTP modules out, not Kaplan's
non-embedding count: one parameter figure across the output. The cost is an overestimate by the
untied input embedding (7.6 % for Qwen3 8B, more for small models), named in the row's note.

**Decision:** `--seq-len` is optional and never taken from the model. Without it the attention
row is left out and `c_tok`'s note says so; the model's maximum context would overstate it
(Qwen3 8B at its 40 960 tokens: 74 % of the parameter term, while most of its pre-training ran
at 4 096 tokens, where the term is 7 %). A value above `max_position_embeddings` is an error.

FLOPs display as `1.9 × 10^24 FLOPs`; `--json` keeps the exact value.

## Tokens

At most one option sets `D`; each takes a finite number above 0 and enters as its own symbol
(`D_set`, `R_set`, `C_set`, `days_set`, `budget_set`), so the rows keep the ids `D` and `R`
whatever their source.

| Option | Rows |
| --- | --- |
| `--tokens D` (e.g. `15e12`) | `D = D_set` |
| `--tokens-per-param R` | `R = R_set`, `D = R · P_active` |
| none | `R = 20`, the Chinchilla compute-optimal ratio (Hoffmann et al. 2022), named in the note; `D = R · P_active` |
| `--flops C` | `C_budget = C_set` |
| `--days T` (needs hardware) | `t_budget = days_set · 24`, `C_budget = t_budget · 3600 · F_eff · 10^12` |
| `--budget M` (needs a price above 0) | `t_budget = budget_set / price`, then `C_budget` as for `--days` |

**Decision:** at most one option sets `D`, and a budget is one of them: FLOPs per token come
first so a budget can be divided by them, and a budget buys `D = floor(C_budget / c_tok)` whole
tokens. One source per run means the output always says where `D` came from.

 Unless `D` came from a ratio, the row
`D / P_active` shows the ratio it implies; MoE models also show `D / P_total`.

**Decision:** the parameter count `N` in the ratio is `P_active`, the parameters used per token
(MTP modules excluded); for a dense model it equals the total. Chinchilla was fitted on dense
models, where the two are the same; for MoE, active parameters set the compute per token, and
the ratio to all parameters is shown beside it (DeepSeek-V3: 394 per active, 22 per parameter).

## Compute-optimal size

With a budget (`--flops`, `--days` or `--budget`), the section adds what Chinchilla would train
for the same compute: from `C = 6 · N · D` and `D = 20 · N`, `N_opt = floor(sqrt(C / 120))` and
`D_opt = 20 · N_opt` (Hoffmann et al. 2022). Comparing `N_opt` with the model's `P_active` says
whether the budget would be better spent on a larger or a smaller model. It is the published
rule of thumb, not a scaling-law fit; `C` here includes the attention term, which Chinchilla's
`6ND` leaves out.

## Time and cost

Only with hardware ([hardware profile](hardware-profile.md)):

| Row | Formula | Display |
| --- | --- | --- |
| Achieved throughput, all devices `F_eff` | `n_dev · F_dev · mfu` | TFLOPS |
| Training time `t_h` | `C / (F_eff · 10^12) / 3600` | hours |
| Training time in days `t_d` | `t_h / 24` | days |
| Device-hours `dev_h` | `t_h · n_dev` | hours |
| Cost `cost` | `t_h · price`, only with a price | the price's currency |

The time is compute only, as the row's note says: it assumes the run achieves `mfu` of the dense
BF16 peak throughout, with no restarts, evaluation or idle devices. `mfu` is the main lever and
the main uncertainty; the shipped profiles say where theirs comes from. Checked against published
runs, `6 · N · D` reproduces Llama 3 405B's published budget of 3.8 × 10^25 FLOPs
([research](research/2026-12-15_published-runs.md)). Durations show three
significant digits below 1 000, one decimal above.
