# llm-arch-cli

Command-line calculator for decoder-only Transformer LLMs: from a JSON architecture (a Hugging Face `config.json`, an llm-arch model spec or a hand-written design) it counts parameters per component and estimates memory and the time and cost of training.

`CLAUDE.md` is a symlink to this file; Claude Code, Codex, OpenCode and Pi all read it.

## Read before working

Start at [docs/README.md](docs/README.md), the documentation router and its
maintenance policy. Read [conventions](docs/conventions.md) for every change, then
only the subject document for the area you touch. Do not load every document or
assume undocumented patterns.

## Documentation

`docs/` is the project's self-maintained knowledge base. The full policy is in
`docs/README.md`; the fundamentals:

- Update docs in the same change as behavior, patterns and decisions.
- Keep every document reachable from `docs/README.md` and every link valid;
  `uv run python scripts/check_docs.py` checks it (also part of `uv run pytest`).
- Give each rule one home, marked inline with `**Rule:**`, `**Decision:**` or
  `**Sensitive:**`; elsewhere link to it instead of copying it. Every `**Decision:**` also
  gets one line with its reason in [docs/decisions.md](docs/decisions.md) (checked).
- Split a document past about 300 lines of mixed topics; restructure as a side
  effect of the current task and fix inbound links in the same change.
- Plans and tasks live in [TASKS.md](TASKS.md), not in `docs/`. Research goes to
  `docs/research/` as dated, frozen snapshots.

## Commands

```bash
uv sync                                   # install
uv run pytest                             # tests, including the docs check
uv run ruff check --fix && uv run ruff format   # lint and format
uv run llm-arch                           # run the CLI
```

Dependencies change only through `uv add` / `uv remove` (`--dev` for tooling).
Never use `pip`.

## Agent configuration

Skills live in `.agents/skills/<name>/SKILL.md`, commands in
`.agents/commands/<name>.md`. Tool directories (`.claude/`, `.codex/`, `.opencode/`,
`.pi/`) hold only tool settings and relative symlinks; see
[development](docs/development.md#coding-agent-configuration). A command that Codex
must also run belongs in a skill, because Codex has no project commands.

## Rules

- Write behavior tests with every change and run `uv run pytest` and
  `uv run ruff check` before finishing.
- Never read or print `.env`; settings come from environment variables.
- Every number comes from a formula string evaluated by the formula evaluator, so `--explain` shows
  exactly what produced it.
- No defaults in the model file: every required field is given, a missing one is an error
  naming it, and a feature the model lacks is an absent section. Only a Hugging Face config may
  be completed on the fly, with `--set`. Hardware and training values never enter the model
  file: they come from a hardware profile and options.
- Training time and cost are rough heuristics: name every assumption (FLOPs per token, MFU,
  tokens per parameter) next to the result.
