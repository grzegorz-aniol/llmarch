---
related: ["README.md", "conventions.md"]
---

# Testing

[Documentation index](README.md)

Owner of: test layers, how to run them and what each must cover.

## Running

```bash
uv run pytest                 # everything
uv run pytest tests/test_x.py -k name   # one test
```

## Layers

- **Unit** - `tests/`, no network or external services; fast enough to run on
  every change. `tests/conftest.py` points `LLMARCH_HARDWARE_DIR` at an empty folder, so no
  test sees the profiles in the developer's own config folder.
- **Presets as fixtures** - the shipped presets (`src/llmarch/data/presets/`) are real
  models; `tests/test_params.py` requires every preset's total to equal its Hub reference
  count exactly, and every row to equal its formula evaluated on the symbols.
- **Hugging Face configs** - `tests/fixtures/hf_configs/` holds the `config.json` of every
  preset, downloaded once from the Hub; tests never use the network.
- **Hub responses** - `tests/fixtures/hub/` holds recorded answers of the Hub API; the tests
  replace `hub._get` with a lookup in them.
- **Web engine parity** - `tests/test_training_memory.py` pins five training-memory scenarios to
  the results of the web calculator's `js/engine.js`, computed once with Node.
- **Documentation** - `tests/test_docs.py` runs `scripts/check_docs.py`, so broken
  links, orphaned documents and a decisions index out of step with the `**Decision:**`
  markers fail the suite; `tests/test_check_docs.py` tests that last check.

<!-- Add integration or end-to-end layers when they exist: what they cover, what
they need running, how to start it. -->

## Writing tests

- **Rule:** test behavior through the public interface, not private helpers.
- **Rule:** a bug fix starts with a test that reproduces the bug.
