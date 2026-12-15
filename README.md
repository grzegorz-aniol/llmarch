# llm-arch-cli

Command-line calculator for decoder-only Transformer LLMs. From a JSON architecture (a Hugging Face
`config.json`, an llm-arch model spec or a hand-written design) it counts parameters per component
(token embedding, LM head, attention, MLP, experts, norms) and estimates memory and the time and cost
of training on a given number of tokens and hardware.

Its formulas come from the llm-arch web calculator
(https://grzegorz-aniol.github.io/llm-arch/); this project is the reference implementation. Status: empty skeleton; the plan is in
[TASKS.md](TASKS.md), the documentation starts at [docs/README.md](docs/README.md).

```bash
uv sync
uv run llm-arch
```
