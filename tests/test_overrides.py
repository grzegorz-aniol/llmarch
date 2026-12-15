import json
from pathlib import Path

import pytest

from llm_arch_cli.hf import ConfigError, import_config
from llm_arch_cli.overrides import MISSING, OverrideError, apply_overrides

QWEN3_8B = json.loads(
    (Path(__file__).parent / "fixtures" / "hf_configs" / "qwen3-8b.json").read_text(
        encoding="utf-8"
    )
)


def test_a_removed_key_fails_with_a_hint_and_the_hinted_set_fixes_it():
    config = {k: v for k, v in QWEN3_8B.items() if k != "num_key_value_heads"}
    with pytest.raises(ConfigError) as error:
        import_config(config)
    hint = str(error.value).split("add --set ")[1].replace("<int>", "8")
    assert hint == "num_key_value_heads=8"
    patched, changes = apply_overrides(config, [hint])
    assert import_config(patched).model.num_key_value_heads == 8
    assert changes[0].old is MISSING and not changes[0].replaced
    assert changes[0].describe() == "--set num_key_value_heads=8 filled a key the config lacks"


def test_values_are_json_with_a_plain_string_fallback():
    patched, _ = apply_overrides(
        {}, ["a=128", "b=false", "c=0.5", "d=null", 'e="7"', "f=silu", "g=[1, 2]", "h=x=y"]
    )
    assert patched == {
        "a": 128,
        "b": False,
        "c": 0.5,
        "d": None,
        "e": "7",
        "f": "silu",
        "g": [1, 2],
        "h": "x=y",
    }


def test_a_replaced_value_is_reported_and_the_input_is_not_modified():
    config = {"head_dim": 64, "nested": {"vocab_size": 10}}
    patched, changes = apply_overrides(config, ["head_dim=128", "nested.vocab_size=10"])
    assert config == {"head_dim": 64, "nested": {"vocab_size": 10}}
    assert patched["head_dim"] == 128
    assert changes[0].replaced
    assert changes[0].describe() == "--set head_dim=128 replaced the config value 64"
    assert not changes[1].replaced
    assert changes[1].describe() == "--set nested.vocab_size=10 matches the config value"


def test_a_value_of_another_type_counts_as_replaced():
    _, changes = apply_overrides({"head_dim": 128, "tie": True}, ["head_dim=128.0", "tie=1"])
    assert [c.replaced for c in changes] == [True, True]


def test_dotted_keys_reach_into_text_config():
    config = {"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}}
    patched, _ = apply_overrides(config, ["text_config.vocab_size=262208"])
    assert patched["text_config"] == {"model_type": "gemma3_text", "vocab_size": 262208}


@pytest.mark.parametrize(
    ("assignment", "message"),
    [
        ("head_dim", "--set 'head_dim': expected KEY=VALUE"),
        ("=5", "--set '=5': expected KEY=VALUE"),
        ("a..b=1", "--set 'a..b=1': expected KEY=VALUE"),
        (
            "text_config.vocab_size=1",
            "--set text_config.vocab_size: config.json has no object text_config",
        ),
        ("head_dim.x=1", "--set head_dim.x: config.json has no object head_dim"),
    ],
)
def test_rejects_an_assignment_it_cannot_apply(assignment, message):
    with pytest.raises(OverrideError) as error:
        apply_overrides({"head_dim": 64}, [assignment])
    assert str(error.value).startswith(message)
