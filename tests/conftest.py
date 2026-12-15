import pytest


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    """An empty user profile folder, so no test reads the machine's own profiles."""
    folder = tmp_path / "hardware"
    folder.mkdir()
    monkeypatch.setenv("LLMARCH_HARDWARE_DIR", str(folder))
    return folder
