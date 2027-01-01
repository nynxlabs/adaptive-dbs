"""The README's status counts agree with the condition pages in docs/."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [(ROOT / "docs" / name).read_text(encoding="utf-8") for name in ("parkinsons.md", "essential-tremor.md")]
REPLICATION = ("planned", "runs", "being checked", "results published")
REWRITING = ("planned", "runs", "matches the original")


def _section(text: str, heading: str) -> str:
    return re.search(rf"^{heading}$(.*?)(?=^#|\Z)", text, re.M | re.S)[1]


def _shown(heading: str, columns: list[str]) -> dict[str, list[int]]:
    table = _section((ROOT / "README.md").read_text(encoding="utf-8"), heading)
    rows = [[c.strip(" *") for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("|")]
    assert rows[0][1:] == columns
    return {row[0]: [int(c.lstrip("~")) for c in row[1:]] for row in rows[2:]}


def _circuit_lines(label: str, pages: list[str] = PAGES) -> list[str]:
    """The states of the pages' "- [label...](link): **state**" lines."""
    return [state for page in pages for state in re.findall(rf"^- \[{label}[^\]]*\]\([^)]*\): \*\*([^*]*)\*\*", page, re.M)]


def _controllers() -> dict[str, str]:
    """Each controller's state, from the tables under an environment. One listed twice counts once."""
    found: dict[str, str] = {}
    lines = [line for page in PAGES for line in _section(page.replace("\n### ", "\n"), "## Environments, and what runs on each").splitlines()]
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else []
        if cells and cells[-1] != "State" and set(cells[-1]) != {"-"}:
            assert found.setdefault(cells[0], cells[-1]) == cells[-1]
    return found


def test_replication_counts():
    """"Runs" counts everything that's here. "Planned" also counts pieces the pages don't name yet."""
    shown = _shown("### Replication", ["Planned", "Runs", "Results published"])
    states = {"Circuits": _circuit_lines("The circuit"), "Controllers": list(_controllers().values())}
    assert set(shown) == set(states)
    for name, (planned, runs, results) in shown.items():
        assert set(states[name]) <= set(REPLICATION)
        next_up = states[name].count("planned")
        assert (runs, results) == (len(states[name]) - next_up, states[name].count("results published"))
        assert planned >= next_up


def test_rewriting_counts():
    shown = _shown("### Rewriting", ["Planned", "Runs", "Of those, match the original"])
    planned, runs, matching = (sum(column) for column in zip(*shown.values()))
    states = _circuit_lines("GPU version")
    assert set(states) <= set(REWRITING)
    assert (runs, matching) == (len(states) - states.count("planned"), states.count("matches the original"))
    assert planned >= states.count("planned")


@pytest.mark.parametrize("page", PAGES)
def test_environments_are_in_order(page):
    """The furthest along come first, and ties go alphabetically."""
    names = re.findall(r"^### (.*)$", _section(page.replace("\n### ", "\n@@@ "), "## Environments, and what runs on each").replace("@@@", "###"), re.M)
    states = _circuit_lines("The (?:circuit|table|test surfaces)", [page])     # a table stands in for a circuit, and isn't counted as one
    assert len(names) == len(states)
    order = [(-REPLICATION.index(state), name.lower()) for name, state in zip(names, states)]
    assert order == sorted(order)
