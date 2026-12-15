---
related: ["README.md", "product.md", "architecture.md"]
---

# Decisions

[Documentation index](README.md)

Owner of: the index of the project's decisions, one line each with the reason. The decision
itself, with its detail, lives next to what it constrains, marked `**Decision:**`; follow the
link before changing one. `scripts/check_docs.py` fails when this index and the markers differ,
so every entry links to exactly one owner and every marker has exactly one entry.

## Product and stack

- **Every input source is named by its option**: guessing a file's kind could silently count the wrong thing. ([product](product.md#scope))
- **Training and hardware are not part of the model**: one model file serves every machine and scenario. ([product](product.md#scope))
- **Training time and cost are heuristics, assumptions printed**: real runs depend on what is not modelled; named assumptions let the reader adjust. ([product](product.md#scope))
- **Formulas are the web calculator's, same strings**: two tools disagreeing on a count would make both suspect. ([product](product.md#scope))
- **`typer` for the command line**: the owner's choice, for typed options and generated help. ([product](product.md#stack))
- **Each task is one commit straight to `main` after a review pass**: one developer, so the review pass stands in for a pull request. ([development](development.md#workflow))
- **No release on PyPI**: a command-line tool, not a library; installed from the repository. ([development](development.md#workflow))

## Model file and import

- **No defaults in the model file**: a silent default changes a count without anyone noticing. ([model file](model-file.md#rules))
- **Keys reuse Hugging Face `config.json` names**: a quantity is never named twice, and conversion stays obvious. ([model file](model-file.md#rules))
- **The file holds only what changes a number or a fact**: fields with no effect are dead weight to validate. ([model file](model-file.md#rules))
- **A missing config value is filled only where Transformers derives it the same way**: then the count is that of the model Transformers builds. ([Hugging Face import](hf-import.md#how-a-config-is-read))

## Engine and output

- **Arithmetic is exact (fractions); `^` takes whole exponents**: counts and FLOPs exceed float precision, and `ceil`/`floor` must not be off by one. ([architecture](architecture.md#formula-evaluator))
- **An option's value enters under its own symbol, named by a row**: rows keep the same id in `--json` wherever their value came from. ([architecture](architecture.md#rows))
- **Options may have defaults, the model file may not; every default is printed**: a printed default cannot be mistaken for an input. ([command line](cli.md#output))

## Hardware

- **A user profile shadows a shipped one of the same name**: correct or tune a shipped profile without editing the package. ([hardware profile](hardware-profile.md#finding-a-profile))
- **`mfu` is 0.4 in every shipped profile**: published large runs imply 0.38-0.43; a measured value goes in a user profile. ([hardware profile](hardware-profile.md#shipped-profiles))

## Training estimate

- **The Training section appears with hardware or any training option**: tokens and FLOPs need no hardware; time and cost come only with it. ([training estimate](training.md))
- **Parameter FLOPs use `P_active` as printed, embeddings in, MTP out**: one parameter figure across the output; the overestimate (7.6 % for Qwen3 8B) is named in the note. ([training estimate](training.md#flops-per-token))
- **`--seq-len` is optional, never taken from the model**: the model's maximum context would overstate the attention FLOPs several times over. ([training estimate](training.md#flops-per-token))
- **One option sets the tokens; a budget buys whole tokens**: the output always says where `D` came from. ([training estimate](training.md#tokens))
- **Tokens per parameter use active parameters**: they set the compute per token for MoE; the ratio to all parameters is shown beside it. ([training estimate](training.md#tokens))

## Memory estimate

- **MLA caches its latent and RoPE key**: that is what vLLM, SGLang and llama.cpp keep, not the full K and V. ([memory estimate](memory.md#inference-memory))
- **MTP modules are not in the inference weights**: llama.cpp drops them; vLLM loads them only for speculative decoding. ([memory estimate](memory.md#inference-memory))
- **`--sharding` defaults to `zero3`**: PyTorch FSDP's default and the usual multi-GPU fine-tuning setup. ([memory estimate](memory.md#training-memory-per-device))
- **An option the chosen method does not use is an error**: a silently ignored option gives an answer the user wrongly trusts. ([memory estimate](memory.md#training-memory-one-gpu))
