import json
import time
from pathlib import Path

import pytest

from llm_arch_cli.hf import ConfigError, import_config, unsupported_reason
from llm_arch_cli.params import model_rows
from llm_arch_cli.presets import PRESETS, preset_names

CONFIGS = Path(__file__).parent / "fixtures" / "hf_configs"


def total(config: dict) -> int:
    rows = model_rows(import_config(config).model).parameters
    return next(r.value for r in rows if r.id == "P_total")


def imported(config: dict) -> dict:
    return import_config(config).data


@pytest.mark.parametrize("name", preset_names())
def test_config_of_every_preset_imports_to_the_preset(name):
    config = json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
    preset = json.loads((PRESETS / f"{name}.json").read_text(encoding="utf-8"))
    data = imported(config)
    assert {k: v for k, v in data.items() if k != "name"} == {
        k: v for k, v in preset.items() if k not in {"name", "reference"}
    }


# Totals from HF Transformers: the model built from its config on the meta device, parameters
# counted (from the web calculator's tests). Configs keep only the keys that matter.
NEOX = {"model_type": "gpt_neox", "hidden_act": "gelu", "tie_word_embeddings": False,
        "rotary_pct": 0.25, "max_position_embeddings": 2048}  # fmt: skip
PHI = {"model_type": "phi", "hidden_act": "gelu_new", "tie_word_embeddings": False,
       "vocab_size": 51200, "max_position_embeddings": 2048}  # fmt: skip
FALCON = {"model_type": "falcon", "vocab_size": 65024, "alibi": False, "bias": False,
          "max_position_embeddings": 2048}  # fmt: skip
STABLE = {"model_type": "stablelm", "vocab_size": 100352, "tie_word_embeddings": False,
          "partial_rotary_factor": 0.25, "max_position_embeddings": 4096}  # fmt: skip
GPTJ = {"n_positions": 2048, "tie_word_embeddings": False}

FAMILY_TOTALS = {
    "opt-125m": ({"model_type": "opt", "hidden_size": 768, "num_hidden_layers": 12,
                  "num_attention_heads": 12, "ffn_dim": 3072, "vocab_size": 50272,
                  "max_position_embeddings": 2048, "enable_bias": True,
                  "word_embed_proj_dim": 768}, 125_239_296),
    "pythia-160m": ({**NEOX, "vocab_size": 50304, "hidden_size": 768, "num_hidden_layers": 12,
                     "num_attention_heads": 12, "intermediate_size": 3072,
                     "use_parallel_residual": True}, 162_322_944),
    "gpt-neox-20b": ({**NEOX, "vocab_size": 50432, "hidden_size": 6144, "num_hidden_layers": 44,
                      "num_attention_heads": 64, "intermediate_size": 24576}, 20_554_567_680),
    "phi-1_5": ({**PHI, "hidden_size": 2048, "num_hidden_layers": 24, "num_attention_heads": 32,
                 "intermediate_size": 8192, "partial_rotary_factor": 0.5}, 1_418_270_720),
    "falcon-7b": ({**FALCON, "hidden_size": 4544, "num_hidden_layers": 32,
                   "num_attention_heads": 71, "multi_query": True, "parallel_attn": True},
                  6_921_720_704),
    "falcon-40b": ({**FALCON, "hidden_size": 8192, "num_hidden_layers": 60,
                    "num_attention_heads": 128, "num_kv_heads": 8,
                    "new_decoder_architecture": True, "parallel_attn": True}, 41_303_293_952),
    "falcon-11B": ({**FALCON, "hidden_size": 4096, "num_hidden_layers": 60,
                    "num_attention_heads": 32, "num_kv_heads": 8, "ffn_hidden_size": 16384,
                    "multi_query": True, "new_decoder_architecture": True,
                    "num_ln_in_parallel_attn": 1, "parallel_attn": True,
                    "tie_word_embeddings": False}, 11_102_822_400),
    "falcon-rw-1b": ({**FALCON, "vocab_size": 50304, "hidden_size": 2048,
                      "num_hidden_layers": 24, "num_attention_heads": 32, "multi_query": False,
                      "parallel_attn": False, "bias": True, "alibi": True}, 1_311_625_216),
    "falcon-7b-old-name": ({**FALCON, "model_type": "RefinedWebModel", "hidden_size": 4544,
                            "n_layer": 32, "n_head": 71, "multi_query": True,
                            "parallel_attn": True}, 6_921_720_704),
    "falcon-40b-old-name": ({**FALCON, "model_type": "RefinedWeb", "hidden_size": 8192,
                             "n_layer": 60, "n_head": 128, "n_head_kv": 8,
                             "parallel_attn": True}, 41_303_293_952),
    "codegen-350M": ({"model_type": "codegen", "vocab_size": 51200, "n_embd": 1024,
                      "n_layer": 20, "n_head": 16, "rotary_dim": 32, **GPTJ}, 356_712_448),
    "gpt-j-6b": ({"model_type": "gptj", "vocab_size": 50400, "n_embd": 4096, "n_layer": 28,
                  "n_head": 16, "rotary_dim": 64, **GPTJ}, 6_050_882_784),
    "stablelm-2-1_6b": ({**STABLE, "hidden_size": 2048, "num_hidden_layers": 24,
                         "num_attention_heads": 32, "num_key_value_heads": 32,
                         "intermediate_size": 5632, "use_qkv_bias": True}, 1_644_515_328),
    "stablelm-2-12b": ({**STABLE, "hidden_size": 5120, "num_hidden_layers": 40,
                        "num_attention_heads": 32, "num_key_value_heads": 8,
                        "intermediate_size": 13824, "use_qkv_bias": False,
                        "use_parallel_residual": True, "qk_layernorm": True}, 12_143_185_920),
    "granite-4.0-1b": ({"model_type": "granitemoehybrid", "hidden_size": 2048,
                        "num_hidden_layers": 40, "num_attention_heads": 16,
                        "num_key_value_heads": 4, "intermediate_size": 4096,
                        "shared_intermediate_size": 4096, "num_local_experts": 0,
                        "vocab_size": 100352, "tie_word_embeddings": True,
                        "max_position_embeddings": 131072,
                        "layer_types": ["attention"] * 40}, 1_631_750_144),
    "lfm2-1.2b-from-attn-idxs": ({"model_type": "lfm2", "vocab_size": 65536,
                                  "hidden_size": 2048, "num_hidden_layers": 16,
                                  "num_attention_heads": 32, "num_key_value_heads": 8,
                                  "max_position_embeddings": 128000,
                                  "full_attn_idxs": [2, 5, 8, 10, 12, 14], "conv_L_cache": 3,
                                  "block_ff_dim": 12288, "block_auto_adjust_ff_dim": True,
                                  "block_ffn_dim_multiplier": 1, "block_multiple_of": 256},
                                 1_170_340_608),
}  # fmt: skip


@pytest.mark.parametrize(("config", "expected"), FAMILY_TOTALS.values(), ids=FAMILY_TOTALS)
def test_family_totals_match_transformers(config, expected):
    assert total(config) == expected


def test_family_details():
    assert imported(FAMILY_TOTALS["opt-125m"][0])["max_position_embeddings"] == 2050
    falcon7 = imported(FAMILY_TOTALS["falcon-7b"][0])
    assert (falcon7["norms_per_layer"], falcon7["num_key_value_heads"]) == (1, 1)
    falcon40 = imported(FAMILY_TOTALS["falcon-40b"][0])
    assert (falcon40["norms_per_layer"], falcon40["num_key_value_heads"]) == (2, 8)
    phi = imported(FAMILY_TOTALS["phi-1_5"][0])
    assert phi["lm_head_bias"] and phi["norms_per_layer"] == 1
    stable = imported(FAMILY_TOTALS["stablelm-2-12b"][0])
    assert stable["qk_norm"] == "full"
    neox = imported({**FAMILY_TOTALS["gpt-neox-20b"][0], "attention_bias": False})
    assert (neox["qkv_bias"], neox["o_proj_bias"], neox["mlp_bias"]) == (False, False, True)


BIGCODE = {"model_type": "gpt_bigcode", "n_embd": 512, "n_layer": 2, "n_head": 8,
           "vocab_size": 100, "n_positions": 1024}  # fmt: skip
QWEN2 = {"model_type": "qwen2", "hidden_size": 1024, "num_hidden_layers": 28,
         "num_attention_heads": 16, "num_key_value_heads": 16, "vocab_size": 100,
         "intermediate_size": 4096, "max_position_embeddings": 32768, "sliding_window": 4096,
         "max_window_layers": 21}  # fmt: skip


def test_gpt_bigcode_is_multi_query_unless_said_otherwise():
    assert imported(BIGCODE)["num_key_value_heads"] == 1
    assert imported({**BIGCODE, "multi_query": False})["num_key_value_heads"] == 8


def test_qwen2_window_applies_from_max_window_layers_only_when_enabled():
    assert imported({**QWEN2, "use_sliding_window": True})["sliding_window"] == {
        "window": 4096,
        "num_layers": 7,
    }
    assert "sliding_window" not in imported({**QWEN2, "use_sliding_window": False})


def test_window_pattern_as_a_string():
    config = {"model_type": "exaone4", "vocab_size": 100, "hidden_size": 64,
              "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 4,
              "intermediate_size": 128, "max_position_embeddings": 4096,
              "sliding_window": 1024, "sliding_window_pattern": "LLLG"}  # fmt: skip
    assert imported(config)["sliding_window"] == {"window": 1024, "num_layers": 6}


def test_multimodal_config_counts_the_text_model_with_the_top_level_tie():
    result = import_config(
        {
            "model_type": "gemma3",
            "tie_word_embeddings": False,
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "vocab_size": 10,
                "intermediate_size": 128,
                "max_position_embeddings": 512,
            },
        }  # fmt: skip
    )
    assert result.multimodal and result.data["tie_word_embeddings"] is False
    assert "only the text model" in result.warnings[0]


QWEN3_MOE = {"model_type": "qwen3_moe", "hidden_size": 8, "num_hidden_layers": 48,
             "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
             "vocab_size": 10, "intermediate_size": 16, "num_experts": 8,
             "num_experts_per_tok": 2, "moe_intermediate_size": 4,
             "max_position_embeddings": 128}  # fmt: skip


def test_moe_layers_are_counted_with_arithmetic():
    assert imported(QWEN3_MOE)["moe"]["num_moe_layers"] == 48
    # Step 2: layers 1, 3, ..., 47 are sparse (24); 1 and 5 forced dense; 0 and 99 are no
    # sparse layers anyway.
    config = {**QWEN3_MOE, "decoder_sparse_step": 2, "mlp_only_layers": [0, 1, 5, 5, 99]}
    data = imported(config)
    assert data["moe"]["num_moe_layers"] == 22
    assert data["intermediate_size"] == 16
    start = time.perf_counter()
    imported({**QWEN3_MOE, "num_hidden_layers": 10**12})
    assert time.perf_counter() - start < 0.2, "a huge layer count must not loop"


def test_a_moe_model_without_dense_layers_needs_no_intermediate_size():
    data = imported({k: v for k, v in QWEN3_MOE.items() if k != "intermediate_size"})
    assert "intermediate_size" not in data and "mlp_bias" not in data


def test_kv_heads_follow_query_heads_only_where_transformers_does():
    llama = {"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "vocab_size": 10, "intermediate_size": 128,
             "max_position_embeddings": 512}  # fmt: skip
    assert imported(llama)["num_key_value_heads"] == 4
    assert imported(llama)["head_dim"] == 16
    with pytest.raises(
        ConfigError, match=r"lacks num_key_value_heads: add --set num_key_value_heads=<int>"
    ):
        import_config({**llama, "model_type": "mistral"})
    with pytest.raises(ConfigError, match=r"lacks head_dim: add --set head_dim=<int>"):
        import_config({**llama, "model_type": "qwen3", "num_key_value_heads": 4})
    with pytest.raises(ConfigError, match=r"not a multiple of num_attention_heads = 3"):
        import_config({**llama, "num_attention_heads": 3})


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**BIGCODE, "n_positions": None}, "lacks max_position_embeddings: add --set max_position_embeddings=<int>"),
        ({**BIGCODE, "vocab_size": "100"}, "vocab_size = '100' is not an integer ≥ 1: fix it with --set vocab_size=<int>"),
        ({**BIGCODE, "n_embd": True}, "n_embd = True is not an integer ≥ 1"),
        ({**BIGCODE, "model_type": None}, "lacks model_type: add --set model_type=<family>"),
        ({**BIGCODE, "model_type": "my_llama"}, "'my_llama' is not a family the importer knows. If the model is built like one of them, add --set model_type=<family>"),
        ({**BIGCODE, "model_type": "qwen3_next"}, "qwen3_next: not a pure Transformer"),
        ({**BIGCODE, "model_type": "deepseek_v32"}, "deepseek_v32: this attention variant"),
        ({**BIGCODE, "model_type": "gemma3n_text"}, "gemma3n_text: this Gemma generation"),
        ({**BIGCODE, "kv_lora_rank": 512}, "gpt_bigcode: multi-head latent attention (MLA) is not supported"),
        ({**BIGCODE, "layer_types": ["mamba", "attention"]}, "gpt_bigcode: hybrid layers (mamba) are not supported"),
        ({**BIGCODE, "activation_function": "tanh"}, "activation_function = 'tanh' is not SiLU, GELU or ReLU: add --set activation_function=silu|gelu|relu"),
        ({**QWEN3_MOE, "num_experts_per_tok": None}, "lacks num_experts_per_tok"),
        ({"text_config": {**BIGCODE, "n_head": None}}, "lacks text_config.num_attention_heads: add --set text_config.num_attention_heads=<int>"),
    ],
)  # fmt: skip
def test_errors_name_the_config_key_and_the_fix(config, message):
    with pytest.raises(ConfigError) as error:
        import_config(config)
    assert message in str(error.value)


def test_the_deny_list_leaves_supported_families_alone():
    for supported in ["llama", "qwen3_moe", "gemma3_text", "deepseek_v3", "kimi_k2", "lfm2_moe"]:
        assert unsupported_reason(supported) is None, supported
    for unsupported in ["deepseek_v4", "kimi_linear", "nemotron_h", "lfm3", "mamba2"]:
        assert unsupported_reason(unsupported), unsupported


def test_name_comes_from_the_config_and_is_cleaned():
    assert imported({**BIGCODE, "_name_or_path": "org/model\n"})["name"] == "org/model"
    assert imported(BIGCODE)["name"] == "gpt_bigcode"
    assert import_config(BIGCODE, "My model").data["name"] == "My model"


def test_warnings_say_what_is_not_counted():
    falcon = import_config(FAMILY_TOTALS["falcon-rw-1b"][0])
    assert any("ALiBi" in w for w in falcon.warnings)
    qwen2_moe = {**QWEN3_MOE, "model_type": "qwen2_moe", "shared_expert_intermediate_size": 32}
    result = import_config(qwen2_moe)
    assert any("sigmoid gate on the shared expert" in w for w in result.warnings)
    assert result.data["moe"]["n_shared_experts"] == 1
