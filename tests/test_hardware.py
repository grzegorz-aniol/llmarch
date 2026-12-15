import json

import pytest

from llm_arch_cli.hardware import (
    HardwareError,
    HardwareOptionsError,
    ProfileNotFound,
    list_profiles,
    parse_hardware,
    resolve_hardware,
)

NONE = {"devices": None, "tflops_per_device": None, "mfu": None, "price_per_hour": None}
H100 = {"name": "8x H100", "devices": 8, "tflops_per_device": 989, "mfu": 0.4}


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    folder = tmp_path / "hardware"
    folder.mkdir()
    monkeypatch.setenv("LLM_ARCH_HARDWARE_DIR", str(folder))
    return folder


def test_no_profile_and_no_options_is_no_hardware():
    assert resolve_hardware(None, NONE) is None


def test_a_shipped_profile_by_name():
    hw = resolve_hardware("rx7900", NONE)
    assert hw is not None and hw.devices == 1 and hw.tflops_per_device == 123 and hw.mfu == 0.4
    assert hw.price_per_hour is None


def test_options_override_single_values():
    hw = resolve_hardware("rx7900", NONE | {"devices": 4, "mfu": 0.3})
    assert hw is not None and (hw.devices, hw.mfu, hw.tflops_per_device) == (4, 0.3, 123)


def test_options_alone_need_the_three_required_values():
    hw = resolve_hardware(None, NONE | {"devices": 8, "tflops_per_device": 989, "mfu": 0.4})
    assert hw is not None and hw.name == "8 × 989 TFLOPS"
    with pytest.raises(HardwareOptionsError, match=r"missing: --tflops-per-device, --mfu"):
        resolve_hardware(None, NONE | {"devices": 8})


def test_a_profile_by_path(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(H100))
    hw = resolve_hardware(str(path), NONE)
    assert hw is not None and hw.name == "8x H100"


def test_a_user_profile_shadows_a_shipped_one(user_dir):
    (user_dir / "rx7900.json").write_text(json.dumps(H100 | {"name": "my card"}))
    hw = resolve_hardware("rx7900", NONE)
    assert hw is not None and hw.name == "my card"
    listed = {p.name: p for p in list_profiles()}
    assert listed["rx7900"].folder == "user"


def test_list_profiles_reports_an_invalid_one(user_dir):
    (user_dir / "broken.json").write_text(json.dumps(H100 | {"mfu": 2}))
    (user_dir / "readme.txt").write_text("not a profile")
    listed = {p.name: p for p in list_profiles()}
    assert (
        listed["broken"].hardware is None
        and listed["broken"].problem == "mfu = 2: must be at most 1"
    )
    assert listed["rx7900"].folder == "shipped"
    assert "readme" not in listed


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"mfu": 0}, "mfu = 0: must be above 0"),
        ({"mfu": 1.5}, "mfu = 1.5: must be at most 1"),
        ({"devices": 0}, "devices = 0: must be at least 1"),
        ({"devices": 2.5}, "devices = 2.5: must be an integer"),
        ({"tflops_per_device": -1}, "tflops_per_device = -1: must be above 0"),
        ({"tflops_per_device": True}, "tflops_per_device = true: must be a number"),
        ({"price_per_hour": -2}, "price_per_hour = -2: must be at least 0"),
        ({"devics": 8}, 'devics: unknown key (did you mean "devices"?)'),
        ({"mfu": None}, "mfu = null: must be a number"),
        ({"note": "x" * 1001}, "note: must be 1 to 1000 printable characters"),
    ],
)
def test_rejects_an_invalid_profile_naming_the_field(change, problem):
    with pytest.raises(HardwareError) as error:
        parse_hardware(H100 | change, "test")
    assert problem in error.value.problems


def test_a_missing_required_field():
    with pytest.raises(HardwareError) as error:
        parse_hardware({"name": "x", "devices": 1, "tflops_per_device": 1}, "test")
    assert error.value.problems == ["mfu: required field is missing"]


@pytest.mark.parametrize("name", ["nope", "a b", "UPPER", ".hidden"])
def test_unknown_or_invalid_names(name):
    with pytest.raises(ProfileNotFound):
        resolve_hardware(name, NONE)


def test_a_value_with_a_slash_is_a_path():
    with pytest.raises(FileNotFoundError):
        resolve_hardware("no/such/profile", NONE)


# Dense BF16 TFLOPS and memory of each shipped profile, as checked on the vendor page in `source`.
VENDORS = ("https://www.nvidia.com/", "https://images.nvidia.com/", "https://www.amd.com/")
SHIPPED_FIGURES = {
    "a100-sxm-80gb": (312, 80),
    "b200": (2250, 180),
    "h100-sxm": (989.5, 80),
    "h200-sxm": (989.5, 141),
    "mi300x": (1307.4, 192),
    "rtx4090": (165.2, 24),
    "rx7900": (123, 24),
}


def test_shipped_profiles_are_valid_and_sourced():
    shipped = {p.name: p.hardware for p in list_profiles() if p.folder == "shipped"}
    assert set(shipped) == set(SHIPPED_FIGURES)
    for name, hw in shipped.items():
        assert hw is not None, name
        assert (hw.tflops_per_device, hw.memory_gb_per_device) == SHIPPED_FIGURES[name]
        assert hw.devices == 1
        assert hw.source is not None and hw.source.startswith(VENDORS), name
        assert hw.note and "mfu" in hw.note


def test_device_memory_is_a_row_in_vendor_gigabytes():
    from llm_arch_cli.hardware import hardware_rows, hardware_symbols
    from llm_arch_cli.rows import Rows

    hw = resolve_hardware("h100-sxm", NONE)
    rows = {r.id: r for r in hardware_rows(hw, Rows(hardware_symbols(hw)))}
    assert rows["mem_dev"].value == 80 * 10**9 and rows["mem_dev"].note == "vendor GB: 10^9 bytes"
