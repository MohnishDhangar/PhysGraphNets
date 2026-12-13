import pytest

from physgraph.general.cpu import ledger


def test_cost_ledger():
    rows = ledger()
    assert all(r["steps"] == 6400 and r["refreshes"] == 1601 for r in rows.values())
    for r in rows.values():
        assert sum(r["fraction"].values()) == pytest.approx(1.0)
        assert 0.47 < r["fraction"]["pc_setup_s"] < 0.48
