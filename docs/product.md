---
related: ["README.md", "architecture.md"]
---

# Product

[Documentation index](README.md)

## What it is

`llm-arch` is a command-line calculator for decoder-only Transformer LLMs. It takes a model
architecture as JSON and computes what follows from it: the parameter count of every component
(token embedding, LM head, attention, MLP, experts, norms), and rough estimates of memory and of
the compute, time and cost needed to train the model on a given number of tokens and hardware.

Its formulas come from the llm-arch web calculator (GitHub Pages `grzegorz-aniol.github.io/llm-arch`,
mirrored to the Hugging Face Space `gangel/llm-arch`), but this project is the reference
implementation: it may go further than the page, and parity with it is not a goal. The web page
is for exploring models by hand; this tool is for scripts, batch runs and quick what-if questions
in a terminal.

## Who it is for

An engineer sizing a model: checking how a real model's parameters split between embeddings and
blocks, or designing a new architecture and asking how long and how much it would take to train it.

## Scope

- **Model input.** Exactly one source, named by its option: our model file (`--arch-model`,
  complete by definition), a Hugging Face `config.json` (`--hf-config`) or Hub repo (`--hf-repo`),
  or a bundled preset. Gaps and errors in a Hugging Face config are fixed on the fly with
  `--set KEY=VALUE`, without editing the file.
- **Hardware input.** A JSON hardware profile (devices, TFLOPS per device, utilisation, price),
  reused between runs, with single values overridable by options. Given hardware, the output adds
  the training estimate to the model's parameters.
- **Parameters.** Exact counts per component, checked against the Hub safetensors count of real
  models, with total, non-embedding and active (MoE) parameters.
- **Training estimate.** FLOPs from the standard 6 · N · D rule, tokens from an explicit number or
  a tokens-per-parameter ratio, then time and cost from the available compute.
- **Output.** A readable table, JSON for scripts, and the formula behind every number on request.

The model file has no defaults: every required field is given and a missing feature is an absent
section ([model file](model-file.md#rules) owns the rule).

**Decision:** the input source is always named explicitly by its option; nothing is guessed from
a file's content.

**Decision:** training and hardware are not part of the model; hardware comes from a profile file
and options, the training scenario from options.

**Decision:** training time and cost are rough heuristics for orders of magnitude, not a
simulation of a training run. Every assumption is named next to the result.

**Decision:** the formulas are the web calculator's (`js/engine.js`), ported with the same
formula strings; this CLI is their reference implementation. Two tools that disagree on a count
would make both suspect, so a change to a formula is a change to both.

## Non-goals

- No drawings, diagrams or web interface: the web calculator owns them.
- No downloading of model weights; only `config.json` and Hub metadata.
- No simulation of parallelism strategies, communication or failures in training estimates.

## Stack

- Python 3.14 with uv, run with `uv run` or `uvx`.
- Standard library for the engine and the Hub fetch: the calculation is arithmetic and needs no
  dependency.
- `typer` for the command line.

**Decision:** `typer` for the command line, the owner's choice: typed options, generated help and
usage errors without hand-written argument parsing.
