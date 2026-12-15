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
llm-arch convert (--hf-config PATH | --hf-repo ORG/NAME) [--set KEY=VALUE ...] [-o FILE]
llm-arch presets
```

- **Main command** (no command name): the model's facts and parameter rows, as an aligned
  table per section (Model, Parameters), then the notes: `--set` changes and import warnings.
- **`convert`** writes the imported [model file](model-file.md) (with `reference` for a repo) to
  stdout or `FILE`, to read, edit and load with `--arch-model`. Its notes go to stderr, so the
  output can be piped.
- **`presets`** lists the shipped models: the name for `--preset`, the display name, the total.

**Rule:** the model comes from exactly one source option, named explicitly; none or two is an
error listing the options. `--set` works only with `--hf-config` and `--hf-repo`
([Hugging Face import](hf-import.md#fixing-a-config-with---set)); model options go without a
command name.

**Rule:** an error in the input is one line on stderr, `llm-arch: <reason>`, and exit code 1.
A `--set` that filled a gap is listed as is; one that replaced a config value and every import
warning are prefixed `warning:`. Unknown options are reported by `typer` with its usage text and
exit code 2.
