---
related: ["README.md", "product.md", "development.md"]
---

# Architecture

[Documentation index](README.md)

<!-- Owner of: components, data flow, data ownership and the code map. Document the
pattern, not every file. Split into `architecture/` only when this passes about
300 lines of mixed topics. -->

## Overview

<!-- One paragraph or a small diagram: the main parts and how a request or job
moves through them. -->

## Components

<!-- One subsection per component: responsibility, inputs, outputs, what it must
never do (**Rule:**), fragile spots (**Sensitive:**). -->

### Formula evaluator

`expr.py` evaluates formula strings such as `n_q / n_kv` or `V · d + min(T, W)` against a
dict of symbol values. Grammar: numbers (`12`, `0.5`), identifiers, `+ - − * · × /`, `^` with a
whole exponent (`10^12`; tighter than unary minus, right to left), parentheses and the functions
`min max ceil floor sqrt`. A port of the web calculator's `js/expr.js`, stricter: a malformed number,
an unknown symbol or function, a wrong argument count, a fractional exponent, a symbol that is
not a finite number (booleans included) and a division by zero are `FormulaError`s quoting the
formula. `substitute` fills formatted values into a formula for `--explain`, and
`format_number` groups thousands with a narrow no-break space.

**Rule:** every number the tool prints is the result of `evaluate` on the formula shown next to
it, never computed separately, so the explanation cannot drift from the value. Never use
Python `eval`.

**Decision:** arithmetic is exact. The parser computes in `fractions.Fraction` and returns an
`int` for a whole result and a `float` otherwise, so parameter counts and FLOPs stay exact
beyond float precision and `ceil`/`floor` cannot be off by one from rounding. For the same
reason `^` takes only whole exponents; `sqrt` is exact for squares and a float otherwise.

### Rows

A section of the output is a list of rows built on one dict of symbols shared by all sections:
the model's fields under their formula symbols (`model_symbols`), then every row's value under
its id, so a later formula can use an earlier result (`P_total` uses `P_attn_all`). A `Row` is a
number with its formula, the formula with numbers filled in, a unit and a note; a `Fact` is a
statement in words with the fields it follows from.

**Rule:** a component the model does not have gets no row and no symbol, so a total's formula
lists only the terms that exist and `--explain` never shows a row of zeros for a missing feature.
A row id never reuses an existing symbol (`Rows.add` refuses it).

**Decision:** an option's value enters under its own symbol (`D_set`, `T_set`, `b_set`) and a row
names it (`D = D_set`). `Rows.add` refuses to overwrite a symbol, and the row keeps the same id
in `--json` whether its value came from an option, a default or a formula.

**Sensitive:** sections run in order on the shared symbols. Parameters use `L_att` and `L_dense`
defined by the properties section, so `model_rows` builds the properties first.

## Code map

- `src/llm_arch_cli/expr.py` - formula evaluator, substitution and number formatting.
- `src/llm_arch_cli/schema.py` - validation of JSON against a dataclass, shared by model files
  and hardware profiles.
- `src/llm_arch_cli/model.py` - model file schema (dataclasses), loading and validation;
  the format is in [model file](model-file.md).
- `src/llm_arch_cli/hardware.py` - hardware profiles; see [hardware profile](hardware-profile.md).
- `src/llm_arch_cli/training.py` - the Training section; see [training estimate](training.md).
- `src/llm_arch_cli/memory.py` - the Inference memory section; see [memory estimate](memory.md).
- `src/llm_arch_cli/training_memory.py` - the Training memory section; same document.
- `src/llm_arch_cli/training_memory_options.py` - its choices and the bytes each implies.
- `src/llm_arch_cli/options.py` - checks of numeric options shared by those sections.
- `src/llm_arch_cli/rows.py` - `Row`, `Fact` and the `Rows` builder that evaluates formulas.
- `src/llm_arch_cli/params.py` - architecture facts and parameter rows of a model; the formulas
  are in [formulas](formulas.md).
- `src/llm_arch_cli/output.py` - the text table, `--explain` and `--json` rendering.
- `src/llm_arch_cli/hf.py` - `config.json` import; see [Hugging Face import](hf-import.md).
- `src/llm_arch_cli/cli.py` - the `typer` app: commands, options, error and warning output.
- `src/llm_arch_cli/sources.py` - the four model source options, exactly one per call.
- `src/llm_arch_cli/hub.py` - `--hf-repo`: Hub fetch and the reference count.
- `src/llm_arch_cli/settings.py` - the only reader of environment variables.
- `src/llm_arch_cli/overrides.py` - `--set KEY=VALUE` edits of a config before the import.
- `src/llm_arch_cli/presets.py` - lists and loads the shipped model files.
- `src/llm_arch_cli/data/presets/` - 21 real models as model files, each with its Hub
  reference count; the name of a preset is its file name without `.json`.
- `src/llm_arch_cli/data/hardware/` - shipped hardware profiles (JSON).
