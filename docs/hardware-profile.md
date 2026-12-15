---
related: ["README.md", "model-file.md", "cli.md", "research/README.md"]
---

# Hardware profile

[Documentation index](README.md)

Owner of: the JSON format of the machine a model is trained on, where profiles are found, and how
options combine with them. Code: `src/llm_arch_cli/hardware.py`.

## Example

```json
{
  "name": "8x H100 SXM, rented",
  "device": "NVIDIA H100 SXM",
  "devices": 8,
  "tflops_per_device": 989,
  "mfu": 0.4,
  "price_per_hour": 20.0,
  "memory_gb_per_device": 80
}
```

**Decision:** hardware never enters the model file; it comes from a profile, reused between runs,
and from options. The training estimate appears only when hardware is given.

**Rule:** a profile follows the model file's rules ([model file](model-file.md#rules)): required
fields present, optional ones absent when unknown, unknown keys and out-of-range values rejected
with the field named. The validator is shared (`src/llm_arch_cli/schema.py`).

## Fields

| Key | Symbol | Value |
| --- | --- | --- |
| `name` | | required, display name |
| `devices` | `n_dev` | required, integer ≥ 1 |
| `tflops_per_device` | `F_dev` | required, number above 0: peak dense BF16 TFLOPS of one device, without sparsity |
| `mfu` | `mfu` | required, number above 0 up to 1: the share of peak a real run achieves (model FLOPs utilisation) |
| `device` | | optional, the device's name |
| `price_per_hour` | `price` | optional, number ≥ 0: the price of all devices together per hour, in any currency |
| `memory_gb_per_device` | | optional, number above 0 |
| `source` | | optional, where `tflops_per_device` comes from (a datasheet URL), up to 500 characters |
| `note` | | optional, up to 1000 characters |

## Finding a profile

`--hardware VALUE` is a path when `VALUE` ends in `.json` or contains `/`; otherwise it is a
profile name (`[a-z0-9][a-z0-9._-]*`) looked up as `NAME.json` in the user's folder, then among
the profiles shipped in `src/llm_arch_cli/data/hardware/`. A user profile shadows a shipped one of
the same name. The user's folder is `LLM_ARCH_HARDWARE_DIR`, else
`$XDG_CONFIG_HOME/llm-arch/hardware`, else `~/.config/llm-arch/hardware` (read in
`src/llm_arch_cli/settings.py`). `llm-arch hardware` lists every profile found, invalid ones with
their first problem.

## Options

`--devices`, `--tflops-per-device`, `--mfu` and `--price-per-hour` override single values of the
profile. Without `--hardware`, the first three are all required and the hardware is named after
them (`8 × 989 TFLOPS`); giving only some is an error naming the missing ones.
