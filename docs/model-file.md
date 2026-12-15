---
related: ["README.md", "product.md", "architecture.md"]
---

# Model file

[Documentation index](README.md)

Owner of: the JSON format that describes one model (`--arch-model PATH`, presets, the output of
`llm-arch convert`), its fields, and the rules for loading it. Code: `src/llm_arch_cli/model.py`,
whose dataclasses are the schema.

## Example

```json
{
  "name": "Qwen3 8B",
  "vocab_size": 151936,
  "hidden_size": 4096,
  "num_hidden_layers": 36,
  "max_position_embeddings": 40960,
  "position_embedding": "rope",
  "tie_word_embeddings": false,
  "lm_head_bias": false,
  "norm_type": "rmsnorm",
  "norms_per_layer": 2,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "qkv_bias": false,
  "o_proj_bias": false,
  "qk_norm": "per_head",
  "mlp_type": "gated",
  "hidden_act": "silu",
  "intermediate_size": 12288,
  "mlp_bias": false
}
```

## Rules

**Decision:** no defaults. Every required field is in the file; a missing one is an error that
names it. A feature the model does not have is an absent section, never a section filled with
zeros. Nothing is clamped: contradicting values are errors.

**Decision:** keys reuse the Hugging Face `config.json` name wherever `config.json` has the
concept (`hidden_size`, `num_key_value_heads`, `intermediate_size`, `kv_lora_rank`, ...), so a
quantity is never named twice; the others get plain names of our own. Formulas use short symbols
(`d`, `n_kv`), listed in the tables below.

**Decision:** the file holds only what changes a number or a reported fact. Details the web
calculator keeps for its drawings (constant scalings, attention score scale, norm position,
parallel attention and MLP, partial RoPE, layers without RoPE) change no count, memory or FLOPs
here and are not part of the format.

**Rule:** loading reports every problem at once, each with its dotted path
(`moe.num_experts_per_tok`): missing field, unknown key (with the closest known key as a hint),
wrong type (`4096.0` is not an integer, `0` is not a boolean), value out of range (integers are
at most 10^12), and contradictions between fields. Validation does work bounded by the size of
the file, never by a value in it.

## Top-level fields

| Key | Symbol | Value |
| --- | --- | --- |
| `name` | | display name, 1 to 120 printable characters |
| `vocab_size` | `V` | integer ≥ 1 |
| `hidden_size` | `d` | integer ≥ 1 |
| `num_hidden_layers` | `L` | integer ≥ 1 |
| `max_position_embeddings` | `P` | integer ≥ 1, the context the model was built for |
| `position_embedding` | | `"rope"` (no parameters) or `"learned"` (a P × d table) |
| `tie_word_embeddings` | | boolean: the LM head reuses the token embedding |
| `lm_head_bias` | | boolean: the LM head has a bias of V values |
| `norm_type` | | `"rmsnorm"` (weight), `"layernorm"` (weight and bias), `"layernorm_no_bias"` |
| `norms_per_layer` | `N_norm` | integer ≥ 0; a final norm after the last layer always exists |
| `num_attention_heads` | `n_q` | integer ≥ 1 |
| `o_proj_bias` | | boolean: the attention output projection has a bias |
| `mlp_type` | | `"gated"` (gate, up, down: 3 matrices) or `"standard"` (up, down: 2) |
| `hidden_act` | | `"silu"`, `"gelu"` or `"relu"`; names the MLP (SwiGLU, GeGLU), no count changes |

Standard attention (MHA, GQA, MQA): required without an `mla` section, not allowed with one.

| Key | Symbol | Value |
| --- | --- | --- |
| `num_key_value_heads` | `n_kv` | integer ≥ 1, at most `n_q`, and `n_q` a multiple of it |
| `head_dim` | `d_h` | integer ≥ 1 |
| `qkv_bias` | | boolean: Q, K and V projections have biases |
| `qk_norm` | | `"none"`, `"per_head"` (one norm of d_h shared by the heads) or `"full"` |

Dense MLP: required when some layer has a dense MLP (no `moe` section, or
`moe.num_moe_layers` < `num_hidden_layers`); not allowed when every layer is MoE.

| Key | Symbol | Value |
| --- | --- | --- |
| `intermediate_size` | `ff` | integer ≥ 1 |
| `mlp_bias` | | boolean |

## Optional sections

Each section is complete when present and absent when the model lacks the feature.

`mla`, multi-head latent attention (DeepSeek-V2/V3, Kimi K2): K and V of every head come from one
compressed latent.

| Key | Symbol | Value |
| --- | --- | --- |
| `q_lora_rank` | `q_lora` | integer ≥ 1, or `null` when Q is projected directly (required either way) |
| `kv_lora_rank` | `kv_lora` | integer ≥ 1 |
| `qk_nope_head_dim` | `d_nope` | integer ≥ 0 |
| `qk_rope_head_dim` | `d_rope` | integer ≥ 0; with `d_nope` at least 1 in total |
| `v_head_dim` | `d_v` | integer ≥ 1 |

`moe`, mixture of experts.

| Key | Symbol | Value |
| --- | --- | --- |
| `num_experts` | `E` | integer ≥ 1, routed experts |
| `num_experts_per_tok` | `k` | integer from 1 to `E` |
| `moe_intermediate_size` | `ff_e` | integer ≥ 1 |
| `num_moe_layers` | `L_moe` | integer from 1 to `L`; the other layers have the dense MLP |
| `n_shared_experts` | `S` | integer ≥ 0 |
| `shared_expert_intermediate_size` | `ff_s` | integer ≥ 1; required when `S` > 0, not allowed when `S` = 0 |
| `router_bias` | | boolean: a score bias of E values per layer (DeepSeek-V3 `e_score_correction_bias`) |

`sliding_window`: some attention layers see only the last `window` tokens.

| Key | Symbol | Value |
| --- | --- | --- |
| `window` | `W` | integer ≥ 1, below `max_position_embeddings` |
| `num_layers` | `L_swa` | integer ≥ 1, at most the attention layers (`L − L_conv`) |

`short_conv`: gated short convolutions instead of attention in some layers (LFM2).

| Key | Symbol | Value |
| --- | --- | --- |
| `num_layers` | `L_conv` | integer ≥ 1, below `L`: at least one attention layer remains |
| `kernel_size` | `k_conv` | integer ≥ 1 |

`mtp`, multi-token prediction modules (DeepSeek-V3).

| Key | Symbol | Value |
| --- | --- | --- |
| `num_nextn_predict_layers` | `n_mtp` | integer ≥ 1 |

`reference`: the count the Hugging Face Hub reports for the published weights, shown next to
ours with the difference.

| Key | Symbol | Value |
| --- | --- | --- |
| `hf_repo` | | `organisation/name`, each part starting with a letter or digit |
| `safetensors_params` | `P_hf` | integer ≥ 1, the safetensors total from the Hub API |
| `not_parameters` | `P_extra` | integer ≥ 0, values safetensors stores that are not parameters of their own |
| `note` | | what `not_parameters` is; required when it is above 0, not allowed at 0 |

**Rule:** a known gap between the Hub count and ours is written down per model in
`not_parameters` and `note`, never inferred: buffers saved with the weights (causal masks,
RoPE `inv_freq`) or a tied LM head stored a second time. The reference count is then
`P_hf − P_extra`, and any remaining difference is a real error in the model file or a formula.
