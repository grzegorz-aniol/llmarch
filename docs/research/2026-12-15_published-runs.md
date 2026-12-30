# Published training runs against the estimate

Date: 2026-12-15. Question: does the training estimate (`6 · N_active · D` plus the attention
term, time at a stated MFU) land near what published runs report, and what utilisation do those
reports imply for the `mfu` in the shipped profiles?

**Verdict:** the FLOPs formula matches the one published total it can be checked against (Llama 3
405B: 3.79 × 10^25 against the paper's 3.8 × 10^25). DeepSeek-V3's published pre-training hours
imply 0.40 of the BF16 peak, and the Llama 3 paper reports 38-43 % BF16 MFU on 8K-16K H100s, so
`mfu` 0.4 is a fair default for a well-run large job. A model card's GPU-hours can cover much more
than the pre-training compute: Llama 3.1 8B's imply only 0.16, so they bound the estimate rather
than test it.

## Sources

All read on 2026-12-15.

- Llama 3.1 model card,
  <https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md>:
  "Training utilized a cumulative of 39.3M GPU hours of computation on H100-80GB (TDP of 700W)
  type hardware"; rows "Llama 3.1 8B | 1.46M", "Llama 3.1 70B | 7.0M", "Llama 3.1 405B | 30.84M"
  GPU hours; "Llama 3.1 was pretrained on ~15 trillion tokens".
- The Llama 3 Herd of Models, <https://arxiv.org/html/2407.21783>: "we pre-train a model with
  405B parameters on 15.6T tokens using a context window of 8K tokens"; "pre-trained using
  3.8×10^25 FLOPs"; "an overall BF16 Model FLOPs Utilization ... of 38-43%" (table 4: 43 % on
  8 192 GPUs and 41 % on 16 384 at sequence 8 192; 38 % at 131 072).
- DeepSeek-V3 Technical Report, <https://arxiv.org/html/2412.19437>: table 1, "in H800 GPU Hours |
  2664K | 119K | 5K | 2788K" (pre-training, context extension, post-training, total); "We set the
  maximum sequence length to 4K during pre-training, and pre-train DeepSeek-V3 on 14.8T tokens";
  "a cluster equipped with 2048 NVIDIA H800 GPUs"; "we introduce an FP8 mixed precision training
  framework".

## Method

The estimate is the tool's own (`llm-arch --preset ... --hardware h100-sxm --json`, commit
`457e965`, "Inverse questions (T17)"). Implied utilisation = `C / (published GPU-hours · 3600 · 989.5 × 10^12)`, the
`h100-sxm` profile's dense BF16 peak. Assumption, not read from a source: the H800 has the H100
SXM's dense BF16 peak (it is the export variant with reduced interconnect).

## Findings

| Run | D | s | C (estimate) | Published GPU-hours | Implied utilisation |
| --- | --- | --- | --- | --- | --- |
| Llama 3.1 8B | 15 × 10^12 | 8 192 | 8.19 × 10^23 | 1.46 M (cumulative) | 0.16 |
| DeepSeek-V3 | 14.8 × 10^12 | 4 096 | 3.79 × 10^24 | 2.664 M (pre-training) | 0.40 |
| Llama 3 405B | 15.6 × 10^12 | 8 192 | 6ND: 3.79 × 10^25 | (paper: 3.8 × 10^25 FLOPs) | paper: 0.38-0.43 |

- **DeepSeek-V3:** per token, `c_param` = 2.25 × 10^11 and `c_attn` = 3.07 × 10^10 FLOPs (MLA
  head sizes, sequence 4 096): the attention term is 12 % of the total. Against the total hours
  (2 788 K, including context extension and post-training) the figure is 0.38; without the
  attention term, 0.35. The run used FP8 matrix multiplies, whose Hopper peak is twice the BF16
  one, so against its own peak the run achieved about 0.20. The tool's estimate at `mfu`
  0.4 on 2 048 devices: 2.66 M device-hours, 54 days.
- **Llama 3.1 8B:** 0.16 is far below the paper's MFU for the 405B. The card's hours are
  "cumulative" training time; what they include besides the 15T-token pre-training (the long-
  context stage, post-training, other work) is not broken down, and smaller models usually run at
  lower MFU. The token count is also approximate ("~15 trillion"). Not used to set `mfu`.
- **Llama 3 405B:** no preset (gated config), so only `6 · N · D` is checked; it reproduces the
  paper's budget to two digits, which suggests the paper counts FLOPs the same way, without the
  attention term.

## What this changes

Nothing in the shipped profiles: `mfu` 0.4 stays, and [training estimate](../training.md) names it
as the main uncertainty. The datacenter profiles' notes already call it an assumption; this
snapshot is the evidence behind it for large H100-class runs.
