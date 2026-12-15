import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_docs.py"
spec = importlib.util.spec_from_file_location("check_docs", SCRIPT)
check_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docs)

OWNER = check_docs.DOCS / "owner.md"


def errors(index: str, owner: str) -> list[str]:
    parsed = {check_docs.DECISIONS: ({}, index), OWNER: ({}, owner)}
    return check_docs.check_decisions(parsed)


def test_one_entry_per_decision_marker_passes():
    owner = "**Decision:** a.\n\n**Decision:** b.\n\n`**Decision:**` in code is not a marker.\n"
    index = "- **A**: why. ([owner](owner.md#x))\n- **B**: why. ([owner](owner.md))\n"
    assert errors(index, owner) == []


def test_a_marker_without_an_entry_fails():
    found = errors("- **A**: why. ([owner](owner.md))\n", "**Decision:** a.\n**Decision:** b.\n")
    assert found == ["docs/owner.md: 2 Decision markers but 1 entries in docs/decisions.md"]


def test_an_entry_without_exactly_one_owner_link_fails():
    found = errors("- **A**: see ([x](owner.md)) and ([y](owner.md))\n", "**Decision:** a.\n")
    assert found[0].startswith("docs/decisions.md: an entry needs one link to its owner")
