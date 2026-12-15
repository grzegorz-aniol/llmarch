---
related: ["README.md", "model-file.md", "research/README.md"]
---

# Hugging Face import

[Documentation index](README.md)

Owner of: turning a Hugging Face `config.json` into a [model file](model-file.md)
(`--hf-config`, `--hf-repo`, `llm-arch convert`). Code: `src/llm_arch_cli/hf.py`. The family
knowledge is ported from the llm-arch web calculator (`js/model.js`).

## How a config is read

1. A multimodal config (`text_config`) is reduced to its text model; `tie_word_embeddings` may
   then come from the top level. The output warns that only the text model is counted.
2. The family is `model_type`. Falcon's older names (`RefinedWebModel`, `RefinedWeb`) load as
   `falcon`. A family on the deny-list is rejected with its reason; a family the importer does not
   know is rejected with the list of known ones.
3. Each field is read from the keys the family uses (`hidden_size`, `n_embd` or `d_model`), with
   the family's fixes: biases, norms per layer for parallel blocks, OPT's two extra position
   rows, MoE and sliding-window layer counts, LFM2's derived MLP width and short-conv layers.
4. The result is validated as a model file, so a contradiction in the config (more KV heads than
   query heads) is reported in model-file terms.

**Decision:** a value the config does not give is filled only where Transformers derives it the
same way for that family, never from a fixed default. Derived: `num_key_value_heads` =
`num_attention_heads` (llama, phi3, olmo, olmo2, olmo3, granite, cohere, cohere2, phi; and by
construction in gpt2, opt, gpt_neox, gptj, codegen), `head_dim` = `hidden_size /
num_attention_heads` (all but qwen3 and the Gemma family), the MLP width `4 · d` (gpt2,
gpt_bigcode, gptj, codegen, falcon), `tie_word_embeddings` from the config class default.
Everything else missing is an error. Checked against Transformers 5.27 by building each
config class with only some keys given; not checked: granitemoehybrid (its class rejects such a
partial config) and kimi_k2 (not in Transformers).

**Rule:** every import error names the config key and the `--set` that fixes it, with the
`text_config.` prefix for multimodal configs, so an agent can retry the same call:
`config.json lacks num_key_value_heads: add --set num_key_value_heads=<int>`. A family not on the
list can be imported as one that is built the same way: `--set model_type=llama`.

**Rule:** no work grows with a value from the config: MoE and window layer counts use
arithmetic, never a loop over `num_hidden_layers`.

## Fixing a config with `--set`

`--set KEY=VALUE` (repeatable, `src/llm_arch_cli/overrides.py`) edits the config in memory before
the import; the file is never touched. Keys are config.json keys, dotted for nested objects
(`text_config.vocab_size`); a dotted key needs its parent object to exist, so `--set` never turns
a config multimodal by accident. A value is parsed as JSON (`128`, `false`, `null`, `"7"`,
`[1, 2]`), anything else is a plain string (`silu`). `null` removes a value: the importer treats
it as absent. Assignments apply in order.

Every `--set` is reported: one that fills a gap, and, as a warning, one that replaced a value the
config had. `--set` with `--arch-model` or `--preset` is an error, because a model file is
complete by definition.

## From a Hub repo

`--hf-repo ORG/NAME` (`src/llm_arch_cli/hub.py`) fetches `config.json` from
`huggingface.co/ORG/NAME/resolve/main/` and the safetensors total from the Hub API
(`/api/models/ORG/NAME?expand[]=safetensors`); never weights. A huggingface.co URL is accepted
in place of the name. `--set` applies to the fetched config as to a file.

The count fills the model's [`reference`](model-file.md#optional-sections). A known gap
between it and our total is written into `not_parameters` with its cause: the vision part of a
multimodal model, a tied LM head stored a second time, MLA's RoPE `inv_freq` buffers, causal-mask
buffers (with GPT-NeoX's `inv_freq` buffers). Any other difference is a warning that a field is probably wrong. Without a count
(no safetensors, or the API failing) the model has no `reference` and a warning says why.

**Sensitive:** `HF_TOKEN` (from the environment, `src/llm_arch_cli/settings.py`) is sent as a
bearer token to huggingface.co only, and never printed. The Hub answers 401 alike for missing,
private and gated repos, so the error says all three. A repo name must match `organisation/name`
before it goes into a URL, and an answer is read up to 10 MiB.

## `llm-arch convert`

`llm-arch convert (--hf-config PATH | --hf-repo ORG/NAME) [--set KEY=VALUE ...] [-o FILE]`
writes the imported model file (with `reference` for a repo) to stdout or `FILE`, so it can be
read, edited and loaded with `--arch-model`. Warnings and `--set` changes go to stderr, so the
output can be piped; a replaced value is prefixed `warning:`. Any error is one line on stderr,
`llm-arch: <reason>`, with exit code 1.

## Families

| Kind | `model_type` |
| --- | --- |
| Gated MLP | llama, mistral, mixtral, qwen2, qwen2_moe, qwen3, qwen3_moe, phi3, olmo, olmo2, olmo3, exaone4, smollm3, gemma, gemma2, gemma3, gemma3_text, granite, granitemoehybrid (pure attention only), cohere, cohere2, stablelm |
| Standard MLP | gpt2, gpt_neox, opt, gpt_bigcode, gptj, starcoder2, codegen, phi, falcon |
| MLA | deepseek_v2, deepseek_v3, kimi_k2 |
| Short convolutions | lfm2, lfm2_moe |

The deny-list (`UNSUPPORTED_TYPES`) rejects hybrid linear-attention and state-space families,
per-layer embeddings (Gemma 3n), Gemma 4, and MLA variants with extra modules (DeepSeek-V3.2 and
later, Kimi Linear, LongCat). A `layer_types` entry other than attention (or `conv` for LFM2)
is rejected as a hybrid layer.

## What is not counted

The import warns when the model has parts the model file cannot hold: the sigmoid gate on a
shared expert (`d` per MoE layer), router and expert biases (gpt_oss), short-conv biases,
OPT's `project_in` / `project_out`, Phi's `qk_layernorm`, the weightless norms of the first
OLMo (our count is slightly too high), and ALiBi positions (no parameters).

## Tests

`tests/fixtures/hf_configs/` holds the `config.json` of every preset, downloaded from the Hub;
each must import to exactly its preset's model file. Family cases with totals from Transformers
(OPT, GPT-NeoX, Phi, Falcon in four designs, CodeGen, GPT-J, StableLM 2, Granite 4.0, LFM2) are
in `tests/test_hf.py`.
