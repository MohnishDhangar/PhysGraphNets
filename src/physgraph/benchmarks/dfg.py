"""Replay the public DFG 2D-3 comparison without a solver or network access."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .score_dfg_histories import official, score


HANDOFF = "a486114d6675dacf35d81d60e419a6c51b79229ed8d2297af7aafcd83f50453e"
VERIFICATION = {
    "PhysGraphNets_Stage3C_Analysis_Inputs.zip": "5c9bdd515f90448aaf9a326cce73199645c4d23f6116d9fe77176edc2844ff24",
    "draglift_q2_cn_lv1-6_dt4.zip": "037a71b18c650847bf193ad2e1d9f2f1330247a9d439e419ddfc8a93d4829d9c",
    "pressure_q2_cn_lv1-6_dt4.zip": "dc49ebecc647701f260646fdee02ee0bdca43d684350ac174939c9d2ead60b6f",
    "DFG_EXTERNAL_COMPARISON.csv": "9a0dec6801b3316a138ca4f430aed9ac4b1c4f30cdc62425b606fde166edb49e",
}
SCALES = {"drag": 2.9437637214, "lift": 0.47748781595, "pressure_difference": 0.11154138872}
CASES = [
    ("polygon h0", "h0_vs_h1_rows", "candidate"),
    ("polygon h1", "h1_vs_h2_rows", "candidate"),
    ("polygon h2", "h1_vs_h2_rows", "reference"),
    ("L32 Nstar 5ms", "PAIRED_ROWS", "reference"),
    ("L32 N1 5ms", "TEMPORAL_PAIRED_ROWS", "candidate"),
    ("L32 N1 2.5ms", "TEMPORAL_PAIRED_ROWS", "reference"),
]


def verified(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def reference_series(forces, probes):
    times = [r[1] for r in forces]
    if times != [r[1] for r in probes] or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Reference timestamps differ or are unordered")
    pressure = [r[6] - r[11] for r in probes]
    if times[-1] != 7.9996875 or not math.isclose(pressure[-1], -.11154138872, abs_tol=1e-10):
        raise ValueError("Unexpected FEATFLOW endpoint or pressure sign")
    return times, dict(drag=[r[3] for r in forces], lift=[r[4] for r in forces], pressure_difference=pressure)


def common_rows(rows, start, reference_times):
    lower = max(start, reference_times[0])
    return [r for r in rows if lower <= r["time_ns"] / 1e9 <= reference_times[-1]]


def replay(handoff):
    """Return absolute and fixed-scale RMS after checking every published row."""
    with ZipFile(io.BytesIO(verified(handoff.read_bytes(), HANDOFF, handoff))) as source:
        files = {name: verified(source.read("verification/" + name), sha, name)
                 for name, sha in VERIFICATION.items()}
    analysis, draglift, pressure, expected = files
    with TemporaryDirectory() as tmp:
        series = []
        for name, member in [(draglift, "bdforces_lv6"), (pressure, "pointvalues_lv6")]:
            path = Path(tmp, name)
            path.write_bytes(files[name])
            series.append(official(path, VERIFICATION[name], member))
        times, signals = reference_series(*series)
    published = list(csv.DictReader(io.StringIO(files[expected].decode())))
    results = []
    with ZipFile(io.BytesIO(files[analysis])) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))["files"]
        for case, basename, arm in CASES:
            entry, = [e for e in manifest if e["file"].endswith("/" + basename + ".json")]
            rows = json.loads(verified(archive.read(entry["file"]), entry["sha256"], basename))
            start_ns = 445_000_000 if case.startswith("L32") else 5_000_000
            grid = range(start_ns, 8_000_000_001, 5_000_000)
            if [r["time_ns"] for r in rows] != list(grid):
                raise ValueError(f"Unexpected internal time grid for {case}")
            for start in (times[0], 6.0):
                selected = common_rows(rows, start, times)
                row = dict(case=case, first_s=str(selected[0]["time_ns"] / 1e9),
                           last_s=str(selected[-1]["time_ns"] / 1e9), count=str(len(selected)))
                absolute = {}
                for quantity, scale in SCALES.items():
                    percent = score(selected, arm, quantity, times, signals[quantity], scale)
                    row[quantity + "_pct"] = f"{percent:.4f}"
                    absolute[quantity + "_absolute_rms"] = percent * scale / 100
                if row != published[len(results)]:
                    raise ValueError(f"Archived comparison differs for {case} at {start} s")
                results.append(row | absolute)
    if len(results) != len(published):
        raise ValueError("Incomplete external comparison")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path)
    rows = replay(parser.parse_args().handoff)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
