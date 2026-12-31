"""The README's status counts and the Parkinson's page agree with the rows in docs/tracker.md."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLICATION = ("planned", "runs", "being checked", "results published")
REWRITING = ("planned", "runs", "matches the original")


def _section(text: str, heading: str) -> str:
    return re.search(rf"^{heading}$(.*?)(?=^#|\Z)", text, re.M | re.S)[1]


def _shown(heading: str, columns: list[str]) -> dict[str, list[int]]:
    table = _section((ROOT / "README.md").read_text(encoding="utf-8"), heading)
    rows = [[c.strip(" *") for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("|")]
    assert rows[0][1:] == columns
    return {row[0]: [int(c.lstrip("~")) for c in row[1:]] for row in rows[2:]}


def _tracked(heading: str, states: tuple[str, ...]) -> list[int]:
    table = _section((ROOT / "docs/tracker.md").read_text(encoding="utf-8"), heading)
    found = [line.split("|")[2].strip() for line in table.splitlines() if line.startswith("|")][2:]
    assert set(found) <= set(states)
    return [found.count(state) for state in states]


def test_replication_counts():
    """"Runs" counts everything that's here. "Planned" also counts pieces the tracker doesn't name yet."""
    shown = _shown("### Replication", ["Planned", "Runs", "Results published"])
    assert set(shown) == {"Circuits", "Controllers"}
    for name, (planned, runs, results) in shown.items():
        next_up, idle, being_checked, published = _tracked(f"## {name}", REPLICATION)
        assert (runs, results) == (idle + being_checked + published, published)
        assert planned >= next_up


def test_rewriting_counts():
    shown = _shown("### Rewriting", ["Planned", "Runs", "Of those, match the original"])
    planned, runs, matching = (sum(column) for column in zip(*shown.values()))
    next_up, idle, matches = _tracked("## Rewrites", REWRITING)
    assert (runs, matching) == (idle + matches, matches)
    assert planned >= next_up


def _states(name: str) -> list[tuple[str, list[str], str]]:
    """Each row with a replication state: its name, its links and that state."""
    found = []
    for line in (ROOT / "docs" / name).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else []
        if circuit := re.fullmatch(r"(\[The circuit\]\(.*\)): \*\*(.*)\*\*\.", line):
            cells = list(circuit.groups())
        state = next((c for c in cells[1:] if c in REPLICATION), None)
        if state:
            found.append((re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cells[0]), re.findall(r"\]\(([^)]*)\)", cells[0]), state))
    return found


def test_parkinsons_page_states():
    """Every circuit and controller in the tracker is on the page, in the same state."""
    tracked = [r for r in _states("tracker.md") if "beta_arv.py" not in r[0]]
    page = _states("parkinsons.md")
    key = lambda rows: sorted((str(links or name.split(",")[0]), state) for name, links, state in rows)
    assert key(page) == key(tracked)
