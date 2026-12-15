---
related: ["README.md", "cli.md", "hardware-profile.md", "architecture.md"]
---

# Training estimate

[Documentation index](README.md)

Owner of: how the Training section is built and every assumption in it. Code:
`src/llm_arch_cli/training.py`. A rough heuristic by design
([product](product.md)): each assumption is a row or a note beside the number it shapes.

**Decision:** the Training section appears when hardware or a training option (`--tokens`,
`--tokens-per-param`) is given. Tokens need no hardware; rows that do come only with it.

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
