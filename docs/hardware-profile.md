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

Hardware never enters the model file ([product](product.md#scope)); a profile keeps it for reuse
between runs, and options override it.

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
| `memory_gb_per_device` | `mem_gb` | optional, number above 0: vendor GB (10^9 bytes), for the per-device fit check |
| `source` | | optional, where `tflops_per_device` comes from (a datasheet URL), up to 500 characters |
| `note` | | optional, up to 1000 characters |

## Finding a profile

`--hardware VALUE` is a path when `VALUE` ends in `.json` or contains `/`; otherwise it is a
profile name (`[a-z0-9][a-z0-9._-]*`) looked up as `NAME.json` in the user's folder, then among
the profiles shipped in `src/llm_arch_cli/data/hardware/`.

**Decision:** a user profile shadows a shipped one of the same name, so a shipped profile can be
corrected or tuned (a measured `mfu`, a price) without editing the installed package.

 The user's folder is `LLM_ARCH_HARDWARE_DIR`, else
`$XDG_CONFIG_HOME/llm-arch/hardware`, else `~/.config/llm-arch/hardware` (read in
`src/llm_arch_cli/settings.py`). `llm-arch hardware` lists every profile found, invalid ones with
their first problem.

## Shipped profiles

`src/llm_arch_cli/data/hardware/`, one device each (`--devices` scales them): `a100-sxm-80gb`,
`b200`, `h100-sxm`, `h200-sxm`, `mi300x`, `rtx4090`, `rx7900`. `llm-arch hardware` shows their
figures.

**Rule:** a shipped profile's `tflops_per_device` and `memory_gb_per_device` are read on the
vendor's page named in `source`, checked on 2026-12-15. Vendors often print BF16 with sparsity
(an asterisk or footnote); the profile takes the dense figure, half of it, and its `note` says
how the number was read. B200 figures are the 8-GPU system's divided by 8.
`tests/test_hardware.py` pins every figure, so a change is deliberate.

**Decision:** `mfu` is 0.4 in every shipped profile. Only `rx7900` measured it
([research](research/2026-12-15_rx7900-xtx-mfu.md)); for the others it is an assumption, said in
the note, which published large runs support: DeepSeek-V3's pre-training hours imply 0.40 of the
BF16 peak and the Llama 3 paper reports 38-43 % ([research](research/2026-12-15_published-runs.md)). No shipped profile has a price, because rental prices vary.

## Options

`--devices`, `--tflops-per-device`, `--mfu` and `--price-per-hour` override single values of the
profile. Without `--hardware`, the first three are all required and the hardware is named after
them (`8 × 989 TFLOPS`); giving only some is an error naming the missing ones.
