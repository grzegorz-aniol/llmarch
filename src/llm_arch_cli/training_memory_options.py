"""Training-memory options: the choices, what each implies in bytes, and how they are checked.

The tables come from the web calculator's `PRECISIONS`, `OPTIMIZERS` and `METHODS` in
`js/engine.js`. The rows built from them are in `training_memory.py`.
"""

from dataclasses import dataclass, fields

from llm_arch_cli.expr import Number
from llm_arch_cli.options import OptionError, whole_in_range

MAX_MICRO_BATCH = 10**6
MAX_RANK = 65536
NF4_CONSTANTS = {True: 0.127, False: 0.5}  # bits of block constants per weight, with/without DQ


@dataclass(frozen=True, slots=True)
class Precision:
    label: str
    b_w: int
    b_g: int
    b_m: int
    b_a: int
    b_st: int
    note: str


PRECISIONS = {
    "fp32": Precision("FP32", 4, 4, 0, 4, 4, "weights, gradients, states and activations in FP32"),
    "amp": Precision(
        "BF16 autocast, FP32 weights", 4, 4, 0, 2, 4,
        "FP32 weights and gradients, BF16 activations (HF Trainer with bf16=True)",
    ),
    "bf16_master": Precision(
        "BF16 + FP32 master copy", 2, 2, 4, 2, 4,
        "BF16 weights and gradients, FP32 master weights and states (DeepSpeed, Megatron)",
    ),
    "bf16_pure": Precision("Pure BF16", 2, 2, 0, 2, 2, "everything in BF16, no FP32 copy"),
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Optimizer:
    label: str
    n_st: int
    b_st: int | None  # bytes per state when fixed by the optimizer, else the precision's
    note: str


OPTIMIZERS = {
    "adamw": Optimizer("AdamW", 2, None, "two states per parameter: m and v"),
    "adamw8": Optimizer(
        "AdamW 8-bit (bitsandbytes)", 2, 1, "two 8-bit states; block-wise scales not counted"
    ),
    "lion": Optimizer("Lion", 1, None, "one state per parameter: momentum"),
    "sgdm": Optimizer("SGD with momentum", 1, None, "one state per parameter: momentum"),
    "sgd": Optimizer("SGD", 0, None, "no optimizer state"),
}
METHODS = {
    "full": "Full training / full fine-tuning",
    "lora": "LoRA (frozen BF16 base, FP32 adapters)",
    "qlora": "QLoRA (frozen 4-bit NF4 base, FP32 adapters)",
}
ATTENTION = {
    "flash": "FlashAttention keeps only the FP32 log-sum-exp per head",
    "eager": "eager attention keeps the s × s softmax per head",
}
LOSSES = {
    "standard": "the full logits are materialized",
    "fused": "fused / chunked cross-entropy never materializes the full logits",
}
LORA_TARGETS = ("all", "attention", "mlp")
# What each sharding splits across the devices, and the memory rows it divides by n_dev.
SHARDING = {
    "zero3": ("weights, gradients and optimizer states split (ZeRO-3, FSDP full shard)",
              ("M_w", "M_master", "M_g", "M_opt", "M_adapter")),
    "zero2": ("gradients and optimizer states split (ZeRO-2)", ("M_master", "M_g", "M_opt")),
    "zero1": ("optimizer states split (ZeRO-1)", ("M_master", "M_opt")),
    "none": ("every device holds everything (plain data parallel)", ()),
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class TrainingMemoryOptions:
    method: str | None = None
    precision: str | None = None
    optimizer: str | None = None
    micro_batch: int | None = None
    checkpointing: bool | None = None
    attention: str | None = None
    loss: str | None = None
    lora_rank: int | None = None
    lora_targets: str | None = None
    double_quant: bool | None = None
    overhead: int | None = None
    sharding: str | None = None


@dataclass(frozen=True, slots=True)
class Choices:
    """The options with their defaults filled in, each with how it was set."""

    method: str
    precision: str
    optimizer: str
    checkpointing: bool
    attention: str
    loss: str
    lora_targets: str
    double_quant: bool
    sharding: str
    given: frozenset[str]

    @property
    def full(self) -> bool:
        return self.method == "full"

    def rule(self, name: str, option: str) -> str:
        return option if name in self.given else f"{option}, default"


def _choice(option: str, value: str | None, allowed, default: str) -> str:
    if value is None:
        return default
    if value not in allowed:
        raise OptionError(f"{option} {value}: must be one of {', '.join(allowed)}")
    return value


def resolve_choices(options: TrainingMemoryOptions) -> Choices:
    """The options with defaults, after checking they fit together.

    Raises:
        OptionError: For an unknown choice, or an option the method does not use.
    """
    method = _choice("--method", options.method, METHODS, "full")
    lora = method in ("lora", "qlora")
    if not lora and (options.lora_rank is not None or options.lora_targets is not None):
        raise OptionError("--lora-rank and --lora-targets need --method lora or qlora")
    if method != "qlora" and options.double_quant is not None:
        raise OptionError("--double-quant needs --method qlora")
    if lora and options.precision is not None:
        raise OptionError(
            "--precision applies to --method full; LoRA keeps a BF16 base and FP32 adapters"
        )
    given = frozenset(f.name for f in fields(options) if getattr(options, f.name) is not None)
    return Choices(
        method=method,
        precision=_choice("--precision", options.precision, PRECISIONS, "amp"),
        optimizer=_choice("--optimizer", options.optimizer, OPTIMIZERS, "adamw"),
        checkpointing=bool(options.checkpointing),
        attention=_choice("--attention", options.attention, ATTENTION, "flash"),
        loss=_choice("--loss", options.loss, LOSSES, "standard"),
        lora_targets=_choice("--lora-targets", options.lora_targets, LORA_TARGETS, "all"),
        double_quant=options.double_quant is not False,
        sharding=_choice("--sharding", options.sharding, SHARDING, "zero3"),
        given=given,
    )


def training_memory_symbols(
    options: TrainingMemoryOptions, choices: Choices, seq_len_given: bool, hardware_given: bool
) -> dict[str, Number]:
    """The bytes and counts each choice implies, under the symbols the formulas use.

    Raises:
        OptionError: Without --seq-len, --sharding without hardware, or a number out of range.
    """
    if not seq_len_given:
        raise OptionError("the training memory estimate needs --seq-len")
    if options.sharding is not None and not hardware_given:
        raise OptionError("--sharding needs hardware: give --hardware or the device options")
    precision = PRECISIONS[choices.precision]
    optimizer = OPTIMIZERS[choices.optimizer]
    full = choices.full
    micro_batch = 1 if options.micro_batch is None else options.micro_batch
    overhead = 10 if options.overhead is None else options.overhead
    symbols: dict[str, Number] = {
        "b_set": whole_in_range("--micro-batch", micro_batch, 1, MAX_MICRO_BATCH),
        "ovh_set": whole_in_range("--overhead", overhead, 0, 100, "percent"),
        "n_st": optimizer.n_st,
        # LoRA trains FP32 adapters (the PEFT default) on a base that computes in BF16.
        "b_st": optimizer.b_st or (precision.b_st if full else 4),
        "b_a": precision.b_a if full else 2,
        "b_w": precision.b_w if full else 2,
        "b_g": precision.b_g if full else 0,
        "b_m": precision.b_m if full else 0,
    }
    if not full:
        rank = 16 if options.lora_rank is None else options.lora_rank
        symbols["r_set"] = whole_in_range("--lora-rank", rank, 1, MAX_RANK)
    if choices.method == "qlora":
        symbols["q_c"] = NF4_CONSTANTS[choices.double_quant]
    return symbols
