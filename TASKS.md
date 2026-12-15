# Tasks

The plan for making `llm-arch` functional. Tick a task in the change that completes it; when a
phase is done, its design notes move into `docs/` (the owning subject document) and leave this file.

## Starting point

The formulas come from the llm-arch web calculator, folder `llm-arch/` on branch `llm-arch` of
`~/personal/sources/grzegorz-aniol.github.io` (engine last changed in commit `40b921a`, 2026-12-12).
Its contract is `llm-arch/AGENTS.md`. The web code is a source to read, not a contract to keep:
this project is the reference implementation and may go further. Parity with the page is not a goal;
later the page may embed JavaScript generated from here (see "Later").

| Web module | What it holds | Use here |
| --- | --- | --- |
| `js/expr.js` | evaluator of formula strings (`+ − · × / ( )`, `min max ceil floor`) | port, first |
| `js/engine.js` | rows of parameters, inference memory, training memory | port the formulas |
| `js/model.js` | fields, limits between fields, `fromHFConfig` with family fixes, deny-list, `explainHFCount` | port the HF import and limits; drop `DEFAULT_ARCH` |
| `data/presets.json` | 21 models with Hub reference counts | convert to model files, use as tests |
| `js/gguf.js` | architecture and tensor count from a GGUF header | later, optional |
| `js/spec.js`, `hub.js`, `steps.js`, `opgraph.js`, `viz.js`, `app.js`, `i18n*.js` | web spec format, model lists, drawings, UI | no |

## Design

**Inputs.** The model comes from exactly one source, named by its option; hardware comes from a
profile file and options; the training scenario from options. Nothing is guessed from a file's
content or name.

| Option | Input | Completeness |
| --- | --- | --- |
| `--arch-model PATH` | our model file | must be complete; no overrides |
| `--hf-config PATH` | a Hugging Face `config.json` on disk | gaps filled with `--set` |
| `--hf-repo ORG/NAME` | a Hub repo: its `config.json` and safetensors count | gaps filled with `--set` |
| `--preset NAME` | a model file shipped with the package | complete |

Exactly one of them is required; two, or none, is an error.

**Model file: no defaults.** Every required field is in the file; a missing one is an error that
names it. A feature the model does not have is an absent section, never a field set to a default
value. Sketch (names to be fixed in T2):

```json
{
  "name": "Qwen3 8B",
  "vocab_size": 151936,
  "hidden_size": 4096,
  "layers": 36,
  "context": 40960,
  "embedding": { "positions": "rope", "tied": false },
  "norm": { "type": "rmsnorm", "per_layer": 2, "position": "pre" },
  "block": { "parallel": false },
  "attention": { "type": "standard", "heads": 32, "kv_heads": 8, "head_dim": 128,
                 "qkv_bias": false, "out_bias": false, "qk_norm": "per_head" },
  "mlp": { "type": "gated", "activation": "silu", "size": 12288, "bias": false }
}
```

Optional sections, each complete when present: `moe` (experts, top-k, expert size, shared
experts, MoE layers, router bias), `sliding_window` (window, layers), `short_conv` (layers,
kernel), `mtp` (modules). `attention.type = "mla"` requires its own fields (q_lora, kv_lora,
d_nope, d_rope, d_v) instead of `kv_heads` and `head_dim`. Values that contradict each other
(top-k > experts, kv_heads > heads, more window layers than layers) are errors, not clamped.

**Hugging Face input.** The importer maps a `config.json` to a model file with the web
calculator's family knowledge. Teams sometimes publish incomplete or wrong configs, so
`--set KEY=VALUE` (repeatable) edits the config in memory before the import, without touching
the file: `--set head_dim=128 --set tie_word_embeddings=false`. Keys are config.json keys, dotted
for nested ones (`text_config.vocab_size`); values are parsed as JSON (number, boolean, string).
`--set` works with `--hf-config` and `--hf-repo`, in `convert` and in the main command; with
`--arch-model` or `--preset` it is an error, because a model file is complete by definition.

- A required value the config does not determine is an error that names the config key to supply,
  e.g. `config.json lacks num_key_value_heads: add --set num_key_value_heads=<int>`, so an agent
  running the tool can fix the call and retry.
- Every `--set` that changed an existing value, not only filled a gap, is reported in the output.
- `llm-arch convert` writes the resulting model file, so it can be read, edited and kept.

**Hardware profile.** The machine used for training rarely changes, so its values live in a JSON
profile instead of being typed every time:

```json
{
  "name": "8x H100 SXM, rented",
  "device": "H100 SXM",
  "devices": 8,
  "tflops_per_device": 989,
  "mfu": 0.4,
  "price_per_hour": 20.0,
  "memory_gb_per_device": 80
}
```

`--hardware PATH` or `--hardware NAME`, where a name is looked up first in the user's folder
(`~/.config/llm-arch/hardware/NAME.json`), then among the profiles shipped in
`src/llm_arch_cli/data/hardware/` (e.g. `rx7900`). A profile follows the model file's rule:
required fields present (`name`, `devices`, `tflops_per_device`, `mfu`), optional ones
(`device`, `price_per_hour`, `memory_gb_per_device`, `source`, `note`) absent when unknown. Options override single values of the
profile (`--devices 4`, `--mfu 0.3`) and can replace it entirely (`--tflops-per-device`, `--devices`,
`--mfu` without a profile).

**Command line (sketch).**

```text
llm-arch (--arch-model PATH | --hf-config PATH | --hf-repo ORG/NAME | --preset NAME)
         [--set KEY=VALUE ...]
         [--hardware PROFILE] [--devices N] [--tflops-per-device N] [--mfu F] [--price-per-hour P]
         [--tokens N | --tokens-per-param R] [--seq-len N]
         [--json] [--explain]
llm-arch convert (--hf-config PATH | --hf-repo ORG/NAME) [--set KEY=VALUE ...] [-o model.json]
llm-arch presets
llm-arch hardware          # lists the profiles found
```

Without hardware the output is the model: parameters per component (token embedding, LM head,
positions, attention, short conv, dense MLP, MoE, norms, MTP), totals, non-embedding, active
parameters, embedding share. With hardware (a profile or the options) it also gives the training
estimate.

**Training heuristic.** Deliberately simple; each constant is a named option, printed next to the
result:

- Tokens: `--tokens`, or `D = R · N` with `--tokens-per-param R`; without either, the Chinchilla
  estimate `R = 20` (Hoffmann et al. 2022), labelled as such.
- FLOPs: `C = 6 · N_active · D` (Kaplan et al. 2020: 2 forward + 4 backward per parameter per
  token), plus the attention term `6 · L_att · s · n_q · d_h · D` as its own row.
- Time: `t = C / (devices · tflops_per_device · 10^12 · mfu)`, with peak dense BF16 TFLOPS and
  `mfu` (model FLOPs utilisation) as stated assumptions from the profile.
- Cost: `t / 3600 · price_per_hour` (the price of the whole setup), only when the price is given.

**Output.** A plain-text table by default, `--json` for scripts, `--explain` adds the formula of
every row: symbols, the same with numbers filled in, the result. Every number is computed by
evaluating that formula string, so the explanation cannot drift from the value. Approximate rows
carry `≈` and their assumption.

**Code layout (planned).** `src/llm_arch_cli/`: `expr.py` (evaluator), `model.py` (model file
schema and validation), `hf.py` (config.json import, `--set`, Hub fetch), `hardware.py` (profiles),
`params.py`, `training.py`, `memory.py` (row builders), `output.py` (table, JSON, explain),
`cli.py` (commands), `data/presets/` (model files), `data/hardware/` (example profiles).

## Phase 0: decisions

- [ ] Project and command name: `llm-arch-cli` / `llm-arch` (provisional, chosen at scaffolding).
- [x] Field names in the model file: our own keys (the model file is not a UI), but where a
  concept exists in Hugging Face `config.json` the key reuses its name (`hidden_size`,
  `num_key_value_heads`, `intermediate_size`, ...), so nothing is named twice. Formulas keep the
  short symbols (`d`, `n_kv`). Recorded in `docs/model-file.md` by T2.
- [x] CLI library: `typer`.
- [ ] Licence: deferred, the project is local development for now.
- [ ] Remote repository on GitHub (public or private), and whether to publish on PyPI.

## Phase 1: engine and parameter count

- [x] **T1. Formula evaluator.** Port `expr.js` to `expr.py`: tokenizer and recursive descent
  parser, Unicode operators, `min max ceil floor`, unknown symbol is an error; never Python `eval`.
  Also `substitute` (numbers into the formula) and number formatting. Done when its tests cover
  precedence, Unicode operators, functions and errors.
- [ ] **T2. Model file schema and validation.** Fix the field names (Phase 0) and write the schema:
  required fields, optional sections, allowed values. Loading rejects a missing field, an unknown
  key, a wrong type or range, and contradicting values, each error naming the field. Bounded work
  for any value (no loop over `layers`). Document the schema in `docs/model-file.md`.
- [ ] **T3. Parameter rows.** Port the parameter formulas: per-layer and all-layer rows for
  embedding, positions, attention (standard and MLA), short conv, dense MLP, MoE, norms, LM head,
  MTP; total, non-embedding, embedding share, active parameters. Row = id, label, formula,
  substituted formula, value, unit, note. Also the text facts (attention type, query heads per KV
  head, MLP type).
- [ ] **T4. Presets as model files.** Convert the web's 21 presets to model files in
  `data/presets/`, each with its Hub reference count. `llm-arch presets` lists them and `--preset
  NAME` loads one. A test requires every count to equal the Hub safetensors count, or differ by a
  documented storage artefact (tied head stored twice, causal-mask and `inv_freq` buffers).

## Phase 2: Hugging Face input

- [ ] **T5. config.json import.** Port `fromHFConfig` with its family fixes, warnings, deny-list
  (unsupported families rejected with a reason) and `explainHFCount`, producing a model file
  (T2). A required value the config does not determine is an error that names the config key to
  supply with `--set`, never a guess. Done when the `config.json` of every preset (stored as test
  fixtures, no network in tests) imports to the preset's model file.
- [ ] **T6. `--set` overrides.** Repeatable `--set KEY=VALUE` applied to the config in memory before
  the import: dotted keys for nested objects, values parsed as JSON with a plain string as fallback.
  Filled gaps and changed values are both listed in the output (changed ones as a warning). Rejected
  with `--arch-model` and `--preset`. Tests: a config with a key removed fails with the hint, the
  same call with `--set` succeeds.
- [ ] **T7. Hub fetch.** `--hf-repo ORG/NAME` reads `config.json` and the safetensors total from the
  Hub API with `urllib`, never weights; `HF_TOKEN` from the environment for gated repos; 401
  reported as "not found, private or gated". Reference count and the difference shown next to ours.
  Tests use recorded responses.
- [ ] **T8. `llm-arch convert`.** Writes the model file from `--hf-config` or `--hf-repo`, with
  `--set` applied and the import warnings printed to stderr.

## Phase 3: command line and output

- [ ] **T9. CLI.** The commands of the Design sketch. Exactly one model source option is required;
  none or two is an error listing the four. Exit code ≠ 0 with a one-line reason on bad input.
- [ ] **T10. Output formats.** Aligned table with grouped thousands and human units (B params,
  GiB, days, PFLOP/s-days), `--json` with raw numbers, `--explain` with formulas. Import warnings
  and `--set` changes printed under the table.
- [ ] **T11. Examples.** `examples/` with a hand-written small model, a dense and an MoE model, a
  config.json with a missing key (run with `--set`), and a hardware profile. A test runs the CLI on
  each.

## Phase 4: hardware, training time and cost

- [ ] **T12. Hardware profile.** Schema and validation as for the model file (required fields, no
  defaults, unknown keys rejected); `--hardware PATH` or `--hardware NAME` from the profiles folder;
  single-value overrides from options; the same values entirely from options without a profile.
  `llm-arch hardware` lists the profiles found. Document in `docs/hardware-profile.md`.
- [ ] **T13. Profiles folder and examples.** User folder `~/.config/llm-arch/hardware/`,
  overridable with `LLM_ARCH_HARDWARE_DIR`. Shipped profiles for common cards (e.g. H100 SXM, H200,
  B200, A100, MI300X, RTX 4090), with dense BF16 peak TFLOPS and memory checked against each
  datasheet, its URL in `source`. `rx7900` (RX 7900 XTX) already exists, with `mfu` 0.4 measured on
  the card (`docs/research/2026-12-15_rx7900-xtx-mfu.md`, `scripts/bench_gpu_mfu.py`).
- [ ] **T14. Tokens.** `--tokens`, or `--tokens-per-param`, or the Chinchilla estimate; for MoE,
  state whether the ratio uses total or active parameters (proposed: active). Rows show D and D / N.
- [ ] **T15. Training FLOPs.** `6 · N_active · D` plus the attention term as its own row, with the
  sources named; MTP modules counted or not, stated in the note. Needs a sequence length
  (`--seq-len`, required for the training estimate, or the model's context, decided here).
- [ ] **T16. Time and cost.** From the hardware: compute time in hours and days, device-hours, and
  cost when the profile has a price. The training section appears only when hardware is given.
- [ ] **T17. Inverse questions.** Given `--days` or `--budget` with hardware: how many tokens fit.
  Given a compute budget only: compute-optimal N and D (Chinchilla, `C = 6ND`, `D = 20N`, so
  `N = √(C / 120)`).
- [ ] **T18. Sanity check against published runs.** Compare the estimate with GPU-hours published
  in model cards or papers (e.g. Llama 3.1, DeepSeek-V3), read from the sources, and note the
  effective utilisation they imply. Save as a dated research snapshot in `docs/research/`; it
  grounds the `mfu` values in the example profiles.

## Phase 5: memory

- [ ] **T19. Inference memory.** Port the inference formulas: weights at `--weight-bits`, KV cache
  (sliding-window and MLA aware), short-conv state, for `--context` and `--batch`. Shown only when
  those options are given. Reference: Qwen3 8B KV cache 147 456 B per token in BF16.
- [ ] **T20. Training memory on one GPU.** Port the training-memory formulas: precision modes,
  optimizers, full / LoRA / QLoRA, activations after Korthikanti et al. 2022, checkpointing,
  FlashAttention, overhead; every choice a CLI option.
- [ ] **T21. Memory per GPU in a training run.** Optional: weights, gradients and optimizer states
  split across the profile's devices (ZeRO-3 / FSDP), activations per device; a warning when the
  run does not fit in `memory_gb_per_device`.

## Phase 6: documentation and release

- [ ] **T22. Formulas document.** `docs/formulas.md` owns every formula and assumption (parameters,
  training heuristic, memory) with its source; `docs/architecture.md` gets the real code map.
- [ ] **T23. README.** What it does, install (`uvx`, `uv tool install`), one example per command
  with real output.
- [ ] **T24. Repository and release.** After Phase 0 decisions: licence file, GitHub repository,
  CI running `uv run pytest` and `uv run ruff check`, optional PyPI release.

## Later, not planned yet

- Export to JavaScript: generate a JS module from the formula definitions (they are strings, so
  they translate directly) for embedding in an HTML page, possibly replacing the web engine.
- GGUF header import (port `gguf.js`).
- Comparing two models side by side (`llm-arch compare a.json b.json`).
