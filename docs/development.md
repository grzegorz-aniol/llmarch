---
related: ["README.md", "conventions.md", "testing.md"]
---

# Development

[Documentation index](README.md)

Owner of: local setup, everyday commands, the coding-agent configuration layout
and the contribution workflow.

## Setup

```bash
uv sync            # create .venv and install the locked dependencies
```

<!-- Add services, environment variables (link their owner) and data needed to run. -->

## Commands

| Task | Command |
| --- | --- |
| Run | `uv run llmarch` |
| Tests | `uv run pytest` |
| Lint and format | `uv run ruff check --fix && uv run ruff format` |
| Documentation check | `uv run python scripts/check_docs.py` |
| Add a dependency | `uv add <pkg>` (tooling: `uv add --dev <pkg>`) |

## Coding-agent configuration

One source of truth serves Claude Code, Codex, OpenCode and Pi.

- `AGENTS.md` - instructions for every agent; `CLAUDE.md` is a symlink to it.
- `.agents/skills/<name>/SKILL.md` - project skills; `.agents/commands/<name>.md` -
  project slash commands. Edit them here only.
- Tool directories hold only settings and relative symlinks. **Rule:** never put
  skill or command content in a tool directory, and never use absolute symlink
  targets (they break on another machine).

| Tool | Reads natively | Links into `.agents/` | Project config |
| --- | --- | --- | --- |
| Claude Code | `CLAUDE.md` (the symlink) | `.claude/skills`, `.claude/commands` | `.claude/settings.json`, `.mcp.json` |
| Codex | `AGENTS.md`, `.agents/skills` | none; no project commands | `.codex/config.toml` (trusted projects only) |
| OpenCode | `AGENTS.md`, `.agents/skills` | `.opencode/commands` | `opencode.json` |
| Pi | `AGENTS.md`, `.agents/skills` | `.pi/prompts` | `.pi/settings.json`, `.pi/mcp.json` |

- **Rule:** command files use only `description` frontmatter and `$ARGUMENTS`;
  positional `$1` means different arguments in different tools.
- Personal, uncommitted overrides: `.claude/settings.local.json` (gitignored). The
  other tools take personal settings from their user-level config in `~`.

## Workflow

Tasks live in [TASKS.md](../TASKS.md) at the repository root: tick a task in the same change
that completes it. The repository is `grzegorz-aniol/llmarch` on GitHub, licensed
Apache 2.0 ([LICENSE](../LICENSE)).

**Decision:** each task is one commit straight to `main`, after `uv run pytest`, `uv run ruff
check` and a review pass of the whole change. One developer works on the project, so the review
pass stands in for a pull request.

**CI:** `.github/workflows/ci.yml` runs `uv run ruff format --check`, `uv run ruff check` and
`uv run pytest` on Python from `.python-version`, for pushes to `main` and pull requests; locally
the same three commands are the check.

**Decision:** no release on PyPI. The project is a command-line tool, not a library, so it is
installed from the repository with `uv tool install` (see the [README](../README.md#install)).
