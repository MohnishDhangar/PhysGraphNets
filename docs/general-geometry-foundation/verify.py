"""Cross-check the compact C0 delivery with Python's standard library."""

import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "evidence"


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Evidence(unittest.TestCase):
    def test_inventory(self):
        files = {}
        for line in (HERE / "SHA256SUMS").read_text().splitlines():
            value, name = line.split("  ", 1)
            self.assertNotIn(name, files)
            files[name] = value
        expected = {
            p.relative_to(HERE).as_posix(): sha(p)
            for p in HERE.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts
        }
        self.assertEqual(files, expected)
        m = read("meshes")
        for name in ("cpu", "storage"):
            self.assertEqual(m["source"], read(name)["source"])
        for name in ("cpu", "meshes", "storage"):
            self.assertEqual(
                read(name)["revision"], read("experiment_manifest")["revision"]
            )
        for name, value in m["source"].items():
            self.assertEqual(sha(ROOT / "src/physgraph/general" / name), value, name)

    def test_time_dependent_round_trip(self):
        data = read("analytical")
        self.assertEqual(data["revision"], read("regression")["revision"])
        self.assertEqual(
            data["revision"], read("experiment_manifest")["supplementary_revision"]
        )
        for name, h in data["code"].items():
            self.assertEqual(sha(ROOT / name), h)
        self.assertEqual(set(data["results"]), set(read("examples")))
        runs = read("meshes")["runs"]
        all_errors = []
        for case, controls in data["results"].items():
            self.assertEqual([c["dt_s"] for c in controls], [0.0025, 0.003125])
            self.assertEqual(len({c["receipt"]["trajectory_id"] for c in controls}), 2)
            for c in controls:
                q = runs[case + "-A"]["quality"]
                self.assertEqual(c["mesh_id"], q["mesh_id"])
                self.assertEqual(c["triangles"], q["triangles"])
                self.assertEqual(c["max_abs"]["trace"], 0.0)
                self.assertTrue(all(0 <= x < 1e-10 for x in c["max_abs"].values()))
                all_errors.append(c["max_abs"])
        self.assertEqual(
            data["max_abs"], {k: max(r[k] for r in all_errors) for k in all_errors[0]}
        )

    def test_legacy_pins(self):
        folder = ROOT / "docs/numerical-foundation-phase-a-b"
        pins = read("compatibility")
        self.assertEqual(pins["ab_current_changes"], [])
        self.assertFalse(pins["policy_change"])
        self.assertEqual(pins["execution_binding"], "UNVERIFIED")
        paths = json.loads((folder / "delivery_manifest.json").read_bytes())["sha256"]
        self.assertEqual(len(paths), pins["delivery_count"])
        for name, value in paths.items():
            self.assertEqual(sha(ROOT / name), value, name)
        for job in ("F32-H1", "R32-H1"):
            table = json.loads((folder / (job + "-resolved.json")).read_bytes())[
                "source"
            ]
            self.assertEqual(len(table), pins["ab_source_count"])
            self.assertEqual(digest(table), pins["ab_runtime_source_id"])
            for name, value in table.items():
                self.assertEqual(sha(ROOT / "src/physgraph" / name), value, name)
        original = json.loads((folder / "regression.json").read_bytes())
        self.assertEqual(read("regression")["demo"]["rows"], original["demo"]["rows"])
        self.assertTrue(all(x["passed"] for x in read("regression")["fenicsx"]["rows"]))

    def test_cases(self):
        m = read("meshes")
        runs, graphs = m["runs"], read("graphs")
        study = read("experiment_manifest")
        with (DATA / "cases.csv").open() as file:
            index = list(csv.DictReader(file))
        self.assertEqual(len(index), len(runs))
        self.assertEqual({r["name"] for r in index}, set(runs))
        self.assertEqual(set(runs), set(graphs))
        self.assertEqual(len(runs), study["case_count"])
        self.assertEqual(len({r["mesh_id"] for r in index}), len(index))
        self.assertEqual(sum("repeat" in r for r in runs.values()), 33)
        self.assertEqual(sum("stokes_errors" in r for r in runs.values()), 4)
        for row in index:
            key = row["name"]
            case = runs[key]
            q = case["quality"]
            g = graphs[key]
            for stage, status in case["status"].items():
                self.assertEqual(row[stage], status)
                self.assertIn(
                    status, ("PASS", "MEASURED", "NOT_TESTED", "IN_MEMORY", "BLOCKED")
                )
            for stage in (
                "specification",
                "validity",
                "generation",
                "quality",
                "mixed",
                "polynomial",
                "manufactured",
                "graph",
            ):
                self.assertEqual(row[stage], "PASS")
            self.assertEqual(row["CFD"], "NOT_TESTED")
            self.assertEqual(row["training"], "BLOCKED")
            self.assertEqual(q["mesh_id"], g["mesh_id"])
            self.assertEqual(q["mesh_id"], row["mesh_id"])
            v, e, t = q["vertices"], q["edges"], q["triangles"]
            self.assertEqual(v - e + t, 0)
            self.assertEqual(g["components"], 1)
            self.assertEqual(g["unique_edges"], e)
            self.assertEqual(g["arcs"], 2 * e)
            self.assertEqual(g["p2"], v + e)
            self.assertEqual(q["mixed_scalars"], 3 * v + 2 * e)
            self.assertEqual(g["mixed_frame_fp64_bytes"], 8 * q["mixed_scalars"])
            self.assertEqual(
                sum(i * n for i, n in enumerate(g["degree_histogram"])), 2 * e
            )
            radius = [g["fraction"][str(i)] for i in (3, 6, 10, 15, 20, 30)]
            self.assertEqual(radius, sorted(radius))
            geo = case["request"]["geometry"]
            box = geo["spec"]["channel"]
            self.assertEqual(
                geo["approximation_id"], digest(["chords/1", box, geo["outline"]])
            )
            self.assertAlmostEqual(
                q["fluid_area"] + q["obstacle_area"], math.prod(box), places=12
            )
            if "repeat" in case:
                self.assertEqual(row["import"], "PASS")
                for k in ("geo_sha256", "mesh_sha256", "version"):
                    self.assertEqual(case["generator"][k], case["repeat"][k])
            else:
                self.assertEqual(row["import"], "IN_MEMORY")
        for group, target in study["max_abs"].items():
            errors = [abs(x) for r in runs.values() for x in r.get(group, {}).values()]
            self.assertTrue(all(map(math.isfinite, errors)))
            self.assertEqual(max(errors), target)
            self.assertLessEqual(target, 1e-8 if group == "stokes_errors" else 1e-10)

    def test_layouts(self):
        pairs = read("comparisons")
        self.assertEqual(len(pairs), 31)
        self.assertEqual(
            sum(p["screen"]["spatial_refinement"] for p in pairs.values()), 6
        )
        self.assertEqual(
            sum(p["screen"]["unseen_mesh_candidate"] for p in pairs.values()), 13
        )
        for name in read("examples"):
            pair = pairs[name + "-B"]
            self.assertTrue(pair["same_body_segments"])
            self.assertFalse(pair["same_oriented_connectivity"])
            self.assertEqual(pair["counts"]["triangles"]["shared"], 0)
            self.assertTrue(pair["screen"]["unseen_mesh_candidate"])
        for suffix, count in (("", 32), ("-H1", 64)):
            h = read("storage")
            p = h["historical_comparisons"]["F32" + suffix + "_vs_R32" + suffix]
            self.assertEqual(p["counts"]["first_layer"]["shared"], count)
            self.assertEqual(p["counts"]["first_layer"]["fraction_smaller"], 1)
            self.assertFalse(p["screen"]["wall_layout"])
            self.assertTrue(p["screen"]["interior_layout"])
            for prefix in ("F32", "R32"):
                self.assertEqual(
                    h["graphs"][prefix + suffix]["probe_hops"][-1],
                    28 if not suffix else 56,
                )

    def test_pins_and_splits(self):
        m = read("sample_metadata")
        h = read("storage")
        s = read("sample_topology")
        self.assertEqual(digest(m), h["reference_id"])
        self.assertEqual(digest(s), m["static_id"])
        self.assertEqual(m["mesh_id"], s["mesh_id"])
        self.assertEqual(m["geometry_id"], s["geometry"]["geometry_id"])
        self.assertFalse(m["training_eligible"] or m["restart"])
        self.assertEqual(h["round_trip_max_abs"], 0)
        old = h["archival_control"]
        self.assertEqual(old["step"] - old["previous_step"], 1)
        self.assertEqual(old["reference_id"], digest(m))
        self.assertFalse(old["restart"])
        for entry in h["storage"]["results"].values():
            self.assertEqual(entry["status"], "PASS")
            self.assertEqual(entry["max_abs_error"], 0)
            self.assertTrue(entry["truncation_detected"])
        splits = read("historical_splits")
        self.assertFalse(splits["rejected_geometry_split"]["passed"])
        self.assertEqual(len(splits["geometry_grouped"]["audit"]["components"]), 1)
        for name in ("geometry_grouped", "diagnostic_mesh_only"):
            split = splits[name]
            expected = split.pop("split_id")
            self.assertEqual(digest(split), expected)
            for part in split["audit"]["components"]:
                self.assertEqual(len({split["assignment"][t] for t in part}), 1)

    def test_resource_records(self):
        cpu = read("cpu")
        self.assertTrue(cpu["packed_equal"])
        self.assertEqual(len(cpu["runs"]), 25)
        for r in cpu["runs"]:
            refresh = sum(v["refresh"] for v in r["rows"])
            self.assertEqual(
                r["events"]["MatLUFactorSym"]["count"],
                refresh if r["policy"] == "allocate" else 1,
            )
            self.assertEqual(r["events"]["MatLUFactorNum"]["count"], refresh)
        for job, ledger in cpu["production"].items():
            groups = read("storage")["observed_steps"][job]["groups"]
            self.assertEqual(sum(g["steps"] for g in groups.values()), ledger["steps"])
            self.assertEqual(groups["refresh"]["steps"], ledger["refreshes"])
            self.assertAlmostEqual(
                sum(ledger["components"].values()), ledger["seconds"]
            )
        costs = read("capacity")["history_every"]
        full = costs["1"]["trajectory_GB"]
        for h in costs.values():
            for n, s in h["scenarios"].items():
                extra = sum(s["equivalent_counts"].values()) - int(n)
                single = extra * full + int(n) * h["trajectory_GB"]
                self.assertAlmostEqual(
                    s["protected_controls"]["total_GB"], 2 * single + 9 * full
                )


if __name__ == "__main__":
    unittest.main()
