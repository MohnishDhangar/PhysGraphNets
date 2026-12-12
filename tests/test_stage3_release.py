import csv
import io

import pytest

from physgraph.benchmarks.dfg import common_rows, reference_series
from physgraph.benchmarks.qualification import UNSPECIFIED


def test_front_minus_rear_and_common_clock():
    times = [.00125, 7.9996875]
    forces = [[0,t,0,2.,3.] for t in times]
    probes = [[0,t,0,0,0,0,.5,0,0,0,0,.61154138872] for t in times]
    _, signals = reference_series(forces, probes)
    assert signals["pressure_difference"] == pytest.approx([-.11154138872]*2)
    with pytest.raises(ValueError, match="timestamps"):
        reference_series(forces, probes[::-1])
    rows = [dict(time_ns=t) for t in (0,445_000_000,7_995_000_000,8_000_000_000)]
    assert common_rows(rows,0,times) == rows[1:3]
    assert common_rows(rows,6,times) == rows[2:3]


def test_released_scalar_pass_is_scoped_to_coverage():
    # Exercise the published user-facing record even without the private input archive.
    from pathlib import Path
    record = Path(__file__).resolve().parents[1] / "docs/stage3-release/status.csv"
    rows = list(csv.DictReader(io.StringIO(record.read_text())))
    full, = [r for r in rows if r["comparator"]=="matched original Nstar" and r["quantity"]=="lift"
             and r["samples"]=="1600"]
    assert full["status"]=="PASS" and full["scope"]=="paired scalar coverage"
    assert "10.67023%" in full["measured"] and full["application_tolerance"]==UNSPECIFIED
    fields, = [r for r in rows if r["quantity"]=="cross-mesh FE discrepancy"]
    assert fields["status"]=="BLOCKED"
    assert not any(r["evidence"].endswith("review_status.json") for r in rows)
