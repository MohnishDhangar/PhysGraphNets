"""Compare released Stage 3B rows with FEATFLOW level-6 raw histories, offline.

Arguments: Stage 3C analysis inputs ZIP, official draglift ZIP, official pressure ZIP.
Prints benchmark-scale normalized RMS percentages at shared physical times.
"""
import argparse
from bisect import bisect_left
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def official(path, digest, member):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected benchmark archive: {path}")
    with ZipFile(path) as archive:
        return [list(map(float, line.split())) for line in archive.read(member).splitlines()
                if line.strip() and not line.startswith(b"#")]


def score(rows, arm, quantity, times, series, scale):
    squared = []
    for row in rows:
        t = row["time_ns"] / 1e9
        i = bisect_left(times, t)
        if times[i] == t:
            value = series[i]
        else:
            weight = (t - times[i-1]) / (times[i] - times[i-1])
            value = series[i-1] + weight * (series[i] - series[i-1])
        squared.append(((row[arm][quantity] - value) / scale) ** 2)
    return 100 * sqrt(mean(squared))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("analysis", "draglift", "pressure"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    forces = official(args.draglift, "037a71b18c650847bf193ad2e1d9f2f1330247a9d439e419ddfc8a93d4829d9c", "bdforces_lv6")
    probes = official(args.pressure, "dc49ebecc647701f260646fdee02ee0bdca43d684350ac174939c9d2ead60b6f", "pointvalues_lv6")
    times = [r[1] for r in forces]
    assert times == [r[1] for r in probes] and all(b > a for a, b in zip(times, times[1:]))
    quantities = [
        ("drag", [r[3] for r in forces], 2.9437637214),
        ("lift", [r[4] for r in forces], 0.47748781595),
        ("pressure_difference", [r[6] - r[11] for r in probes], 0.11154138872),
    ]
    cases = [
        ("polygon h0", "h0_vs_h1_rows.json", "candidate"),
        ("polygon h1", "h1_vs_h2_rows.json", "candidate"),
        ("polygon h2", "h1_vs_h2_rows.json", "reference"),
        ("L32 Nstar 5ms", "PAIRED_ROWS.json", "reference"),
        ("L32 N1 5ms", "TEMPORAL_PAIRED_ROWS.json", "candidate"),
        ("L32 N1 2.5ms", "TEMPORAL_PAIRED_ROWS.json", "reference"),
    ]
    print("case,first_s,last_s,count,drag_pct,lift_pct,pressure_difference_pct")
    with ZipFile(args.analysis) as archive:
        manifest = {item["file"]: item["sha256"] for item in json.loads(archive.read("MANIFEST.json"))["files"]}
        for case, basename, arm in cases:
            name, = [p for p in manifest if p.endswith("/" + basename)]
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != manifest[name]:
                raise ValueError(f"Corrupt comparison rows: {name}")
            rows = json.loads(payload)
            assert all(b["time_ns"] - a["time_ns"] == 5_000_000 for a, b in zip(rows, rows[1:]))
            for start in (times[0], 6.0):
                selected = [r for r in rows if start <= r["time_ns"] / 1e9 <= times[-1]]
                errors = [score(selected, arm, key, times, values, scale) for key, values, scale in quantities]
                print(case, selected[0]["time_ns"]/1e9, selected[-1]["time_ns"]/1e9,
                      len(selected), *(f"{e:.4f}" for e in errors), sep=",")


if __name__ == "__main__":
    main()
