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
dict of symbol values. Grammar: numbers (`12`, `0.5`), identifiers, `+ - − * · × /`, parentheses
and the functions `min max ceil floor`. A port of the web calculator's `js/expr.js`, stricter:
a malformed number, an unknown symbol or function, a wrong argument count, a symbol that is
not a finite number (booleans included) and a division by zero are `FormulaError`s quoting the
formula. `substitute` fills formatted values into a formula for `--explain`, and
`format_number` groups thousands with a narrow no-break space.

**Rule:** every number the tool prints is the result of `evaluate` on the formula shown next to
it, never computed separately, so the explanation cannot drift from the value. Never use
Python `eval`.

**Decision:** arithmetic is exact. The parser computes in `fractions.Fraction` and returns an
`int` for a whole result and a `float` otherwise, so parameter counts and FLOPs stay exact
beyond float precision and `ceil`/`floor` cannot be off by one from rounding.

## Code map

<!-- Where things live, one line each:
- `src/<package>/<module>.py` - what lives there.
Sketch the pattern for repeated structures instead of listing every file. -->

- `src/llm_arch_cli/expr.py` - formula evaluator, substitution and number formatting.
- `src/llm_arch_cli/model.py` - model file schema (dataclasses), loading and validation;
  the format is in [model file](model-file.md).
- `src/llm_arch_cli/data/hardware/` - shipped hardware profiles (JSON).
