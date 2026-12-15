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
| Run | `uv run llm-arch` |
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
that completes it. Branching and release steps are added when the repository gets a remote.

**Decision:** while the project is local, each task is one commit straight to `main`, after
`uv run pytest`, `uv run ruff check` and a review pass of the whole change. There is no remote to
open pull requests on, so the review pass stands in for one.

**CI:** `.github/workflows/ci.yml` runs `uv run ruff format --check`, `uv run ruff check` and
`uv run pytest` on Python from `.python-version`, for pushes to `main` and pull requests. It
runs once the repository is on GitHub; locally the same three commands are the check.
