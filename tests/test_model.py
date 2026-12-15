import copy
import json

import pytest

from llm_arch_cli.model import Mla, Model, ModelError, Moe, load_model, parse_model

QWEN3_8B = {
    "name": "Qwen3 8B",
    "vocab_size": 151936,
    "hidden_size": 4096,
    "num_hidden_layers": 36,
    "max_position_embeddings": 40960,
    "position_embedding": "rope",
    "tie_word_embeddings": False,
    "lm_head_bias": False,
    "norm_type": "rmsnorm",
    "norms_per_layer": 2,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "qkv_bias": False,
    "o_proj_bias": False,
    "qk_norm": "per_head",
    "mlp_type": "gated",
    "hidden_act": "silu",
    "intermediate_size": 12288,
    "mlp_bias": False,
}

DEEPSEEK_V3 = {
    "name": "DeepSeek-V3",
    "vocab_size": 129280,
    "hidden_size": 7168,
    "num_hidden_layers": 61,
    "max_position_embeddings": 163840,
    "position_embedding": "rope",
    "tie_word_embeddings": False,
    "lm_head_bias": False,
    "norm_type": "rmsnorm",
    "norms_per_layer": 2,
    "num_attention_heads": 128,
    "o_proj_bias": False,
    "mlp_type": "gated",
    "hidden_act": "silu",
    "intermediate_size": 18432,
    "mlp_bias": False,
    "mla": {
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    },
    "moe": {
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "num_moe_layers": 58,
        "n_shared_experts": 1,
        "shared_expert_intermediate_size": 2048,
        "router_bias": True,
    },
    "mtp": {"num_nextn_predict_layers": 1},
}


def changed(base: dict, **changes) -> dict:
    """A copy of base with top-level or dotted keys set; a value of ... removes the key."""
    data = copy.deepcopy(base)
    for dotted, value in changes.items():
        *parents, key = dotted.split("__")
        target = data
        for parent in parents:
            target = target[parent]
        if value is ...:
            del target[key]
        else:
            target[key] = value
    return data


def problems_of(data: object) -> list[str]:
    with pytest.raises(ModelError) as error:
        parse_model(data)
    return error.value.problems


def test_loads_a_complete_dense_model():
    model = parse_model(QWEN3_8B)
    assert model.hidden_size == 4096
    assert model.num_key_value_heads == 8
    assert model.mla is None and model.moe is None and model.sliding_window is None
    assert model.attention_layers == 36
    assert model.dense_layers == 36


def test_loads_mla_moe_and_mtp_sections():
    model = parse_model(DEEPSEEK_V3)
    assert model.mla == Mla(1536, 512, 128, 64, 128)
    assert isinstance(model.moe, Moe) and model.moe.num_experts == 256
    assert model.mtp is not None and model.mtp.num_nextn_predict_layers == 1
    assert model.dense_layers == 3
    assert model.num_key_value_heads is None


def test_mla_without_q_compression_takes_an_explicit_null():
    model = parse_model(changed(DEEPSEEK_V3, mla__q_lora_rank=None))
    assert model.mla is not None and model.mla.q_lora_rank is None


def test_loads_sliding_window_and_short_conv_sections():
    data = changed(
        QWEN3_8B,
        sliding_window={"window": 4096, "num_layers": 20},
        short_conv={"num_layers": 10, "kernel_size": 3},
    )
    model = parse_model(data)
    assert model.attention_layers == 26
    assert model.sliding_window is not None and model.sliding_window.window == 4096


def test_loads_a_model_file_from_disk(tmp_path):
    path = tmp_path / "qwen.json"
    path.write_text(json.dumps(QWEN3_8B), encoding="utf-8")
    assert isinstance(load_model(path), Model)


def test_invalid_json_names_the_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ModelError, match="broken.json") as error:
        load_model(path)
    assert "not valid JSON" in error.value.problems[0]


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        ([], "the model file: must be a JSON object"),
        (changed(QWEN3_8B, hidden_size=...), "hidden_size: required field is missing"),
        (changed(QWEN3_8B, hidden_layers=36), 'hidden_layers: unknown key (did you mean "num_'),
        (changed(QWEN3_8B, hidden_size=4096.0), "hidden_size = 4096.0: must be an integer"),
        (changed(QWEN3_8B, hidden_size="4096"), 'hidden_size = "4096": must be an integer'),
        (changed(QWEN3_8B, hidden_size=True), "hidden_size = true: must be an integer"),
        (changed(QWEN3_8B, hidden_size=0), "hidden_size = 0: must be at least 1"),
        (changed(QWEN3_8B, hidden_size=10**13), f"hidden_size = {10**13}: must be at most"),
        (changed(QWEN3_8B, tie_word_embeddings=0), "tie_word_embeddings = 0: must be true"),
        (changed(QWEN3_8B, norm_type="batchnorm"), 'norm_type = "batchnorm": must be one of'),
        (changed(QWEN3_8B, head_dim=None), "head_dim = null: must be an integer"),
        (changed(QWEN3_8B, name=""), "name: must be 1 to 120 printable characters"),
        (changed(QWEN3_8B, name="a\nb"), "name: must be 1 to 120 printable characters"),
        (changed(QWEN3_8B, moe=[]), "moe: must be a JSON object"),
        (changed(DEEPSEEK_V3, mla__kv_lora_rank=...), "mla.kv_lora_rank: required field"),
        (changed(DEEPSEEK_V3, mla__q_lora_rank=...), "mla.q_lora_rank: required field is missing"),
        (changed(DEEPSEEK_V3, moe__top_k=8), "moe.top_k: unknown key"),
    ],
)
def test_rejects_a_field_naming_it(data, problem):
    assert any(p.startswith(problem) for p in problems_of(data)), problems_of(data)


def test_reports_every_problem_at_once():
    data = changed(QWEN3_8B, hidden_size=..., vocab_size=-1, colour="red")
    assert len(problems_of(data)) == 3


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        (changed(QWEN3_8B, num_key_value_heads=64), "num_key_value_heads = 64: more than"),
        (changed(QWEN3_8B, num_key_value_heads=5), "num_attention_heads = 32: not a multiple"),
        (changed(QWEN3_8B, head_dim=...), "head_dim: required without an mla section"),
        (changed(DEEPSEEK_V3, head_dim=128), "head_dim: not allowed with mla"),
        (changed(DEEPSEEK_V3, qk_norm="none"), "qk_norm: not allowed with mla"),
        (
            changed(DEEPSEEK_V3, mla__qk_nope_head_dim=0, mla__qk_rope_head_dim=0),
            "mla.qk_nope_head_dim + mla.qk_rope_head_dim: must be at least 1",
        ),
        (changed(DEEPSEEK_V3, moe__num_experts_per_tok=300), "moe.num_experts_per_tok = 300"),
        (changed(DEEPSEEK_V3, moe__num_moe_layers=62), "moe.num_moe_layers = 62: more than"),
        (
            changed(DEEPSEEK_V3, moe__shared_expert_intermediate_size=...),
            "moe.shared_expert_intermediate_size: required when n_shared_experts > 0",
        ),
        (
            changed(DEEPSEEK_V3, moe__n_shared_experts=0),
            "moe.shared_expert_intermediate_size: not allowed when n_shared_experts = 0",
        ),
        (changed(DEEPSEEK_V3, intermediate_size=...), "intermediate_size: required when some"),
        (
            changed(DEEPSEEK_V3, moe__num_moe_layers=61),
            "intermediate_size: not allowed when every layer is MoE",
        ),
        (
            changed(QWEN3_8B, short_conv={"num_layers": 36, "kernel_size": 3}),
            "short_conv.num_layers = 36: must leave at least one attention layer",
        ),
        (
            changed(
                QWEN3_8B,
                short_conv={"num_layers": 30, "kernel_size": 3},
                sliding_window={"window": 512, "num_layers": 7},
            ),
            "sliding_window.num_layers = 7: more than the attention layers = 6",
        ),
        (
            changed(QWEN3_8B, sliding_window={"window": 40960, "num_layers": 1}),
            "sliding_window.window = 40960: not below max_position_embeddings",
        ),
    ],
)
def test_rejects_contradicting_fields(data, problem):
    assert any(p.startswith(problem) for p in problems_of(data)), problems_of(data)


def test_a_model_where_every_layer_is_moe_has_no_dense_mlp_fields():
    data = changed(DEEPSEEK_V3, intermediate_size=..., mlp_bias=..., moe__num_moe_layers=61)
    assert parse_model(data).dense_layers == 0


def test_error_message_lists_the_problems_and_the_source():
    with pytest.raises(ModelError) as error:
        parse_model(changed(QWEN3_8B, hidden_size=...), "qwen.json")
    assert str(error.value) == "Invalid qwen.json:\n- hidden_size: required field is missing"


def test_too_many_moe_layers_is_one_problem_not_two():
    assert problems_of(changed(DEEPSEEK_V3, moe__num_moe_layers=62)) == [
        "moe.num_moe_layers = 62: more than num_hidden_layers = 61"
    ]


def test_a_long_wrong_value_is_shortened_in_the_message():
    (problem,) = problems_of(changed(QWEN3_8B, name=list(range(100))))
    assert problem.startswith("name = [0, 1, 2") and problem.endswith("…: must be a string")
    assert len(problem) < 80


REFERENCE = {"hf_repo": "Qwen/Qwen3-8B", "safetensors_params": 8190735360, "not_parameters": 0}


def test_loads_a_reference_count():
    model = parse_model(changed(QWEN3_8B, reference=REFERENCE))
    assert model.reference is not None and model.reference.hf_repo == "Qwen/Qwen3-8B"


@pytest.mark.parametrize(
    ("reference", "problem"),
    [
        (REFERENCE | {"hf_repo": "qwen3"}, 'reference.hf_repo = "qwen3": must look like'),
        (REFERENCE | {"hf_repo": "-a/b"}, 'reference.hf_repo = "-a/b": must look like'),
        (REFERENCE | {"not_parameters": 5}, "reference.note: required to explain"),
        (REFERENCE | {"note": "x"}, "reference.note: not allowed when not_parameters = 0"),
        (
            REFERENCE | {"not_parameters": 10**11, "note": "x"},
            "reference.not_parameters = 100000000000: more than",
        ),
    ],
)
def test_rejects_an_inconsistent_reference(reference, problem):
    assert any(p.startswith(problem) for p in problems_of(changed(QWEN3_8B, reference=reference)))
