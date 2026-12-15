# llmarch

Command-line calculator for decoder-only Transformer LLMs. From a JSON architecture (a Hugging Face
`config.json`, a model file or one of 21 shipped models) it counts parameters per component (token
embedding, LM head, attention, MLP, experts, norms), and on request estimates the FLOPs, time and
cost of training, and the memory of inference and training.

Every number is computed from a formula string, and `--explain` prints that formula with the
numbers filled in. Training time and cost are rough heuristics; each assumption (FLOPs per token,
MFU, tokens per parameter) is printed next to the number it shapes.

Its formulas come from the llm-arch web calculator (https://grzegorz-aniol.github.io/llm-arch/);
this project is the reference implementation.

## Install

Requires [uv](https://docs.astral.sh/uv/). From a clone of this repository:

```bash
uv tool install .            # puts llmarch on the PATH
uvx --from . llmarch --help # or run it without installing
```

For development: `uv sync`, then `uv run llmarch`.

## Examples

The model comes from exactly one of `--preset`, `--arch-model PATH`, `--hf-config PATH` or
`--hf-repo ORG/NAME`. Outputs below are real, trimmed to the lines that matter.

### Parameters

```console
$ llmarch --preset qwen3-8b
...
Parameters
  Token embedding                       622 329 856  ≈ 622 M
  Attention, one layer                  41 943 296  ≈ 41.9 M  (Q projection; K and V projections; output projection; QK-norm weights (one per head dim, shared by heads))
  Dense MLP, one layer                  150 994 944  ≈ 151 M  (gate, up and down matrices)
  ...
  Total parameters                      8 190 735 360  ≈ 8.19 B
  Non-embedding parameters              6 946 075 648  ≈ 6.95 B
  Active parameters per token           8 190 735 360  ≈ 8.19 B  (dense: every parameter is active)
  Reference parameter count             8 190 735 360  ≈ 8.19 B  (Hugging Face safetensors count of Qwen/Qwen3-8B)
  Difference vs reference               0
```

`--explain` adds each row's formula; `--json` gives exact values, formulas and notes for scripts.

### Training time and cost

```console
$ llmarch --preset qwen3-8b --tokens 36e12 --seq-len 4096 --hardware h100-sxm --devices 64 --price-per-hour 150
...
Training
  FLOPs per token                       5.277 × 10^10 FLOPs
  Achieved throughput, all devices      25 331.2 TFLOPS  (peak × MFU)
  Training tokens                       36 000 000 000 000  ≈ 36 T  (--tokens)
  Training FLOPs                        1.9 × 10^24 FLOPs
  Training time                         20 831.3 h  (compute only: no restarts, evaluation or idle time)
  Training time in days                 868 days
  Device-hours                          1 333 205.9 h
  Cost, in the price's currency         3 124 701.4  (--price-per-hour or the profile's price)
```

Without `--tokens` the Chinchilla ratio of 20 tokens per active parameter is used, and says so.
`--flops`, `--days` or `--budget` turn a budget into the tokens it buys.

### Inference memory

```console
$ llmarch --preset qwen3-8b --context 32768 --batch 8 --weight-bits 4.5
...
Inference memory
  Weights                               4 607 288 640 B  ≈ 4.29 GiB  (quantization scales count only as far as w_bits includes them)
  KV cache per token                    147 456 B  ≈ 144 KiB  (every layer is an attention layer)
  KV cache                              38 654 705 664 B  ≈ 36 GiB
  Weights and caches                    43 261 994 304 B  ≈ 40.3 GiB  (activations, runtime buffers and framework overhead not included)
```

Training memory (full, LoRA or QLoRA; precision, optimizer, checkpointing and more) comes with
`--method` and `--seq-len`, and per device with hardware and `--sharding`.

### Shipped models and hardware

```console
$ llmarch presets
command-r-35b          Command R 35B             32.30 B parameters
...
$ llmarch hardware
a100-sxm-80gb    shipped  NVIDIA A100 SXM 80GB, 1 GPU: 1 × 312 TFLOPS, mfu 0.4
b200             shipped  NVIDIA B200, 1 GPU: 1 × 2250 TFLOPS, mfu 0.4
h100-sxm         shipped  NVIDIA H100 SXM, 1 GPU: 1 × 989.5 TFLOPS, mfu 0.4
...
```

Your own profiles go in `~/.config/llmarch/hardware/` (or `LLMARCH_HARDWARE_DIR`).

### Converting a Hugging Face config

```console
$ llmarch convert --hf-config examples/config-missing-kv-heads.json --set num_key_value_heads=8 -o mistral.json
--set num_key_value_heads=8 filled a key the config lacks
wrote mistral.json
```

A config that lacks a key the family cannot derive is an error naming the `--set` that fixes it.
`--hf-repo ORG/NAME` fetches the config from the Hub (`HF_TOKEN` for gated repos) and compares the
count with the Hub's.

## Documentation

Start at [docs/README.md](docs/README.md): model file, Hugging Face import, command line,
hardware profiles, formulas, training and memory estimates. The plan is in [TASKS.md](TASKS.md).

## Licence

Apache 2.0, see [LICENSE](LICENSE).
