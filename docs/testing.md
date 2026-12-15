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
  every change.
- **Fixtures** - `tests/fixtures/models/` holds model files of real models, converted from the
  web calculator's presets; their parameter counts are checked against the Hub safetensors
  counts.
- **Documentation** - `tests/test_docs.py` runs `scripts/check_docs.py`, so broken
  links and orphaned documents fail the suite.

<!-- Add integration or end-to-end layers when they exist: what they cover, what
they need running, how to start it. -->

## Writing tests

- **Rule:** test behavior through the public interface, not private helpers.
- **Rule:** a bug fix starts with a test that reproduces the bug.
