---
related: ["README.md", "hf-import.md", "model-file.md"]
---

# Command line

[Documentation index](README.md)

Owner of: the commands, their options and what they print. Code: `src/llm_arch_cli/cli.py`
(`typer`), with the model source rules in `src/llm_arch_cli/sources.py`.

## Commands

```text
llm-arch (--arch-model PATH | --hf-config PATH | --hf-repo ORG/NAME | --preset NAME)
         [--set KEY=VALUE ...]
         [--hardware PATH|NAME] [--devices N] [--tflops-per-device F] [--mfu F] [--price-per-hour P]
         [--tokens N | --tokens-per-param R | --flops C | --days T | --budget M] [--seq-len N]
         [--context T [--batch B] [--weight-bits W] [--kv-bits K]]
         [--method M] [--precision P] [--optimizer O] [--micro-batch B] [--checkpointing]
         [--attention A] [--loss L] [--lora-rank R] [--lora-targets T] [--double-quant]
         [--overhead PERCENT] [--sharding S]
         [--json | --explain]
llm-arch convert (--hf-config PATH | --hf-repo ORG/NAME) [--set KEY=VALUE ...] [-o FILE]
llm-arch presets
llm-arch hardware
```

- **Main command** (no command name): the model's facts and parameter rows, as an aligned
  table per section (Model, Parameters), then the notes: `--set` changes and import warnings.
- **`convert`** writes the imported [model file](model-file.md) (with `reference` for a repo) to
  stdout or `FILE`, to read, edit and load with `--arch-model`. Its notes go to stderr, so the
  output can be piped.
- **`presets`** lists the shipped models: the name for `--preset`, the display name, the total.
- **`hardware`** lists the hardware profiles found ([hardware profile](hardware-profile.md)).
  With hardware given, the main command adds a Hardware section; with hardware or a token option,
  a Training section ([training estimate](training.md)); with `--context`, an Inference memory
  section; with a training-memory option and `--seq-len`, a Training memory section, and with
  hardware too, a Training memory per device section ([memory estimate](memory.md)).

## Examples

`examples/` holds inputs to try; `tests/test_examples.py` runs the CLI on each.

```bash
uv run llm-arch --arch-model examples/tiny-model.json          # hand-written, 16M
uv run llm-arch --arch-model examples/dense-sliding-window.json --explain
uv run llm-arch --arch-model examples/moe-model.json --json    # 10.5B total, 2.07B active
uv run llm-arch --hf-config examples/config-missing-kv-heads.json   # fails, names the fix
uv run llm-arch --hf-config examples/config-missing-kv-heads.json --set num_key_value_heads=8
uv run llm-arch --arch-model examples/moe-model.json --hardware examples/hardware-8xh100.json
```

## Output

Code: `src/llm_arch_cli/output.py`.

- **Table** (default): one aligned table per section, the row's note in parentheses. Counts
  have their digits grouped with a narrow no-break space; parameter counts from a million on
  add a human figure (`8 190 735 360  ≈ 8.19 B`); percentages show one decimal, ratios three.
  These are display roundings only: the exact value is in `--json` and `--explain`.
- **`--explain`**: under every number, its formula in symbols and the same formula with the
  numbers filled in (`P_total = P_emb + ...`, `= 622 329 856 + ...`); under every fact, the rule
  it follows from.
- **`--json`**: `{"name", "sections": {"model": [...], "parameters": [...]}, "notes": [...]}`.
  A number row has `id`, `label`, `value` (exact: an integer when whole), `unit`, `formula`,
  `substituted` and `note` when there is one; a fact has `id`, `label`, `text`, `rule`.

**Rule:** the output never computes a number of its own: every value shown is a row's value,
which is its formula evaluated ([architecture](architecture.md#formula-evaluator)).

**Rule:** the model comes from exactly one source option ([product](product.md#scope)); none or
two is an error listing the options. `--set` works only with `--hf-config` and `--hf-repo`
([Hugging Face import](hf-import.md#fixing-a-config-with---set)); model options go without a
command name.

**Decision:** options may have defaults, the model file may not. Every default an estimate uses
is printed where it acts: a row or fact whose note or rule says `default` (one sequence, BF16,
`--optimizer, default`). Options describe a scenario typed in a hurry; a printed default cannot be
mistaken for an input, while a default inside a model file would silently change a count.

**Rule:** an error in the input is one line on stderr, `llm-arch: <reason>`, and exit code 1.
A `--set` that filled a gap is listed as is; one that replaced a config value and every import
warning are prefixed `warning:`. Unknown options are reported by `typer` with its usage text and
exit code 2.
