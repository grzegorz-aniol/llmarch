# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.14.1+rocm7.2",
#     "triton-rocm==3.8.0",
#     "numpy",
# ]
#
# [tool.uv]
# link-mode = "hardlink"
# override-dependencies = [
#     "triton ; sys_platform == 'never'",
#     "torchaudio ; sys_platform == 'never'",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-rocm" }
# triton-rocm = { index = "pytorch-rocm" }
#
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm7.2"
# explicit = true
# ///
"""Measure matmul throughput and training MFU of one AMD GPU (ROCm torch standard of this machine).

Run with `uv run --script scripts/bench_gpu_mfu.py`; PEAK is the card's dense BF16 peak
(RX 7900 XTX: 123 TFLOPS). Results for the RX 7900 XTX: docs/research/2026-12-15_rx7900-xtx-mfu.md.
"""

import os

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("AMDGPU_ASIC_ID_TABLE_PATHS", "/usr/share/libdrm")

import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PEAK = 123e12
dev = "cuda"


def timed(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000 / iters


def matmuls():
    print("== matmul (C = A @ B) ==")
    shapes = [
        (4096, 4096, 4096),
        (8192, 8192, 8192),
        (16384, 16384, 16384),
        (8192, 2048, 8192),
        (8192, 8192, 2048),
    ]
    for dtype in (torch.bfloat16, torch.float16):
        for m, k, n in shapes:
            a = torch.randn(m, k, device=dev, dtype=dtype)
            b = torch.randn(k, n, device=dev, dtype=dtype)
            t = timed(lambda a=a, b=b: a @ b, 10 if m < 16384 else 4)
            tf = 2 * m * k * n / t
            print(
                f"{str(dtype):15} {m}x{k}x{n}: {tf / 1e12:6.1f} TFLOPS = {tf / PEAK:5.1%} of peak"
            )
    torch.cuda.empty_cache()


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, s, 3, self.h, d // self.h).transpose(1, 3).unbind(2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, s, d))
        g, u = self.gate_up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Decoder(nn.Module):
    def __init__(self, V, d, L, h, ff):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(L))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def train(name, V, d, L, h, ff, batch, seq, compile_, steps=15):
    torch.manual_seed(0)
    model = Decoder(V, d, L, h, ff).to(dev)
    N = sum(
        p.numel() for p in model.parameters()
    )  # tied: the head matrix counted once, as matmul FLOPs
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    fwd = torch.compile(model) if compile_ else model
    idx = torch.randint(0, V, (batch, seq), device=dev)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(idx[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, V).float(), idx[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / steps
    tokens = batch * (seq - 1)
    f6n = 6 * N * tokens / dt
    fattn = (6 * N + 6 * L * seq * d) * tokens / dt
    mem = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"{name:34} N={N / 1e6:6.1f}M  {tokens / dt:8.0f} tok/s  6N: {f6n / 1e12:5.1f} TFLOPS "
        f"MFU {f6n / PEAK:5.1%}  (+attn {fattn / PEAK:5.1%})  peak mem {mem:4.1f} GiB"
    )


def main():
    print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))
    matmuls()
    print("== training step, BF16 autocast, fused AdamW, tied head ==")
    cfgs = [
        ("small d768 L12 (eager)", 32000, 768, 12, 12, 2048, 16, 1025, False),
        ("medium d1024 L24 (eager)", 32000, 1024, 24, 16, 2816, 8, 1025, False),
        ("large d2048 L16 (eager)", 32000, 2048, 16, 16, 5632, 4, 1025, False),
        ("medium d1024 L24 (compile)", 32000, 1024, 24, 16, 2816, 8, 1025, True),
        ("large d2048 L16 (compile)", 32000, 2048, 16, 16, 5632, 4, 1025, True),
    ]
    for cfg in cfgs:
        try:
            train(*cfg)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception as e:  # report and continue: one failing config should not hide the others
            print(f"{cfg[0]:34} FAILED: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
