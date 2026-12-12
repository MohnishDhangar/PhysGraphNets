"""Build the final qualification views from the immutable Stage 3 closeout."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from .dfg import SCALES, verified
from physgraph.experiments.stage3b.airfoil import stationarity

CLOSEOUT = "d3cec34212e7178e9edf53047e1b532b5adc6814eeccdc9472786c38bb0ead10"
DECISIONS = "38bede3043a2c4add782125aa00459889f6c80285e234e91948ec818e20383fe"
UNSPECIFIED = "APPLICATION_TOLERANCE_UNSPECIFIED"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def records(path, separate):
    with ZipFile(io.BytesIO(verified(path.read_bytes(), CLOSEOUT, path))) as z:
        manifest = dict(line.split("  ", 1)[::-1] for line in z.read("SHA256SUMS").decode().splitlines())
        require(len(manifest) == 86 and set(manifest) | {"SHA256SUMS"} == set(z.namelist())
                and len(z.infolist()) == 87 and z.testzip() is None, "Closeout manifest or CRC")
        files = {n: verified(z.read(n), h, n) for n, h in manifest.items()}
    require(verified(separate.read_bytes(), DECISIONS, separate) == files["decision.csv"], "Decision mismatch")
    return files


def origin(family, mesh, arm, dt):
    return dict(family=family, mesh=mesh, solver_arm=arm, timestep=dt)


def row(context, interval, samples, quantity, comparator, scope, criterion, measured, status,
        source, use, limitation, denominator="absolute / unscaled"):
    return dict(**context, interval=interval, samples=samples, quantity=quantity, comparator=comparator,
                scope=scope, criterion=criterion, measured=measured, status=status, denominator=denominator,
                allowed_use=use, limitation=limitation, application_tolerance=("NOT_APPLICABLE" if context["family"] in ("Stage 3C","Software") else UNSPECIFIED), evidence=source)


def component_rows(files):
    rows = []
    seen = set()
    for name in sorted(files):
        if not name.startswith(("receipts/projection-", "receipts/step0")):
            continue
        receipt = json.loads(files[name])
        kind, backend = receipt["experiment"], receipt["backend"]
        seen.add((kind, backend))
        require(receipt["status"] == "passed" and receipt["result"]["passed"], name)
        context = origin("Stage 3C", "DFG original L16", backend + " FP64 block GMRES", "5 ms")
        result = receipt["result"]
        if kind == "projection":
            require(set(result["fields"]) == {"startup","wake","divergent","near_feasible"}, name)
            for field, r in result["fields"].items():
                require(r["passed"] and r["trace_change"] == 0 and r["kkt_residual"]["accepted"], name)
                measured = (f"{r['candidate_s']:.6f} s vs direct {r['direct_s']:.6f} s; trace change 0; "
                            f"KKT {r['kkt_residual']['absolute']:.4g}; weak continuity "
                            f"{r['diagnostics']['weak_divergence']:.4g}; mass parity {r['parity_mass_l2']:.4g}")
                rows.append(row(context, field, 1, "projection", "direct CPU consistent-mass KKT",
                                "physical projection checks", "Stage 3C KKT, trace, state and observable gates",
                                measured, "PASS", name, "fixed-RHS component comparison", "4 inputs per backend"))
        else:
            for request in ("first", "reused"):
                r = result[request]
                require(r["passed"] and r["residual"]["accepted"], name)
                rows.append(row(context, f"{kind} {request}", 1, "mixed request with scoring",
                                "stored direct solution", "algebraic and state replay",
                                "Stage 3C residual <=1.1e-14 + 2e-10 ||b||; max coefficient error <=1e-9",
                                f"{r['request_with_scoring_s']:.6f} s; relative residual {r['residual']['relative']:.4g}; "
                                f"max coefficient error {r['max_coefficient_error']:.4g}", "PASS",
                                name, "fixed-operator latency", "evolving trajectory cost unmeasured", "RHS norm for relative residual"))
    require(seen == {(k, b) for k in ("projection","step00001","step01201") for b in ("cpu","cuda")}, "Six receipts")
    return rows


def cylinder_rows(files, benchmark):
    rows = []
    pairs = {
        "PAIRED_ROWS": ("original L32","N1 vs Nstar","5 ms","COMPARISON_SUMMARY"),
        "TEMPORAL_PAIRED_ROWS": ("original L32","N1","5 vs 2.5 ms","TEMPORAL_COMPARISON_SUMMARY"),
        "h0_vs_h1_rows": ("fixed L4 polygon h0/h1","Nstar","5 ms","h0_vs_h1_summary"),
        "h1_vs_h2_rows": ("fixed L4 polygon h1/h2","Nstar","5 ms","h1_vs_h2_summary"),
    }
    for r in csv_rows(files["cylinder/internal.csv"]):
        mesh, arm, dt, summary = pairs[r["case"]]
        d = json.loads(files[f"cylinder/{summary}.json"])
        q = r["quantity"]
        full = float(r["first_s"]) < 6
        pct = float(r["pct"])
        rows.append(row(origin("DFG cylinder",mesh,arm,dt),r["first_s"]+"–8 s",int(r["count"]),q,
                        d["candidate"]+" vs "+d["reference"], "full-window metric screen" if full else "wake score coverage",
                        "Stage 3B <=5% per metric over full pair" if full else "401 common wake times",
                        f"{float(r['absolute_rms']):.8g} absolute RMS; {pct:.5f}%",
                        "FAIL" if full and pct > 5 else "PASS", "cylinder/internal.csv",
                        "discrete sensitivity", "continuum uncertainty open", r["scale"] + (" fixed" if q in SCALES else " reference FE L2 RMS")))
    for name, (mesh, arm, dt, base) in pairs.items():
        source = f"cylinder/{base}.json"
        d = json.loads(files[source])
        rows.append(row(origin("DFG cylinder",mesh,arm,dt),"0.445–8 s" if "PAIRED" in name else "0.005–8 s",
                        d["paired_steps"],"joint fields, loads, trace, flux and weak divergence",d["reference"],
                        "historical joint screen","Stage 3B 5% on all five RMS metrics; trace <=1e-12, |flux| <=0.00205, weak divergence <=0.02",
                        "maxima "+json.dumps(d["maxima"],sort_keys=True),
                        "PASS" if d["historical_ceilings_pass"] else "FAIL",source,"aggregate discrete screen",
                        "original full interval only","FE reference norms and fixed observable scales"))
    for b in benchmark:
        c = b["case"]
        mesh = c if c.startswith("polygon") else "original L32"
        arm = "Nstar" if c.startswith("polygon") or "Nstar" in c else "N1"
        for q, scale in SCALES.items():
            rows.append(row(origin("DFG cylinder",mesh,arm,"2.5 ms" if "2.5ms" in c else "5 ms"),
                            b["first_s"]+"–"+b["last_s"]+" s",int(b["count"]),q,"FEATFLOW level 6",
                            "external scorer replay","05d0f7e: exact printed row and unshifted time support",
                            f"{float(b[q+'_absolute_rms']):.8g} absolute RMS; {b[q+'_pct']}%","PASS",
                            "benchmark.csv","signed external observable comparison","physical accuracy tolerance open",str(scale)+" fixed"))
    context = origin("DFG cylinder","original L16","NGSolve full Newton","5 ms")
    for source in ("receipts/ng-independent-rescore.json","cylinder/independent-b59cedcf593d.json"):
        d = json.loads(files[source])
        if "times_s" in d:
            ts, fields = d["times_s"], d["results"]["fields"]
            passed = all(d["results"]["checks"].values())
        else:
            ts = [r["time_ns"]/1e9 for r in d["rows"]]
            fields = {k:v["relative_l2"] for k,v in d["field"].items()}
            passed = d["historical_ceilings_pass"]
        require(passed,source)
        rows.append(row(context,f"{min(ts)}–{max(ts)} s",len(ts),"relative FE velocity and pressure",
                        "original FE control","discrete slice reproduction","producer field and observable gates",
                        json.dumps(fields),"PASS",source,"reproduce this slice","checkpoint-seeded slice","reference FE norms"))
    for r in csv_rows(files["cylinder/returned_ng.csv"]):
        n = int(r["count"])
        for key, value in r.items():
            if key in ("start_s","end_s","count"):
                continue
            relative = key.endswith("relative_L2")
            screened = relative and n == 1076
            rows.append(row(context,r["start_s"]+"–8 s",n,key,"original L16 reference",
                            "discrete FE metric" if screened else "paired diagnostic coverage",
                            "<=5% Stage 3B relative FE error" if screened else f"{n} paired samples",
                            value,"PASS" if not screened or float(value)<=.05 else "FAIL","cylinder/returned_ng.csv",
                            "step-524 seeded autonomous comparison","steps 1–524 outside resume",
                            "reference FE norm" if relative else "absolute / unscaled"))
    for source, comparator, percent in [("cylinder/returned_r1_archive.csv","immutable original archive","pct_fixed_scale"),
                                        ("cylinder/r1_vs_original.csv","matched original Nstar","fixed_scale_pct")]:
        for r in csv_rows(files[source]):
            q, n = r["quantity"], int(r["count"])
            start = r.get("first_s",r.get("start_s"))
            measured = f"{float(r['absolute_rms']):.8g} absolute RMS"
            if r[percent]:
                measured += f"; {float(r[percent]):.5f}%"
            rows.append(row(origin("DFG cylinder","R1 / original L16; 660 matching oriented facets","Nstar","5 ms"),
                            start+"–8 s",n,q,comparator,"paired scalar coverage",f"{n} common signed scalar samples",
                            measured,"PASS",source,"quantify mesh sensitivity","native R1 FE arrays absent locally",
                            str(SCALES[q])+" fixed" if q in SCALES else "absolute / unscaled"))
    source = "cylinder/matched_sources.json"
    matched = json.loads(files[source])
    require(matched["matched"] == 1600, source)
    pair = origin("DFG cylinder","R1 / original L16","Nstar","5 ms")
    offsets = [a-b for a,b in zip(*[matched["wake_lift_zero_times"][k] for k in ("R1","original")],strict=True)]
    require(len(offsets)==5, source)
    rows.append(row(pair,"6–8 s",401,"lift zero crossings","original Nstar; R1 minus original",
                    "wake timing coverage","five paired linearly interpolated zero crossings",
                    ", ".join(f"{v:.6f} s" for v in offsets),"PASS",source,
                    "measure signed phase offsets","no phase shift applied to RMS"))
    for mesh,arm,dt,interval,quantity,need in [
        ("R1 / original L16","Nstar","5 ms","0.005–8 s","cross-mesh FE discrepancy","Retain R1 native u,p and DOF map at matching times; integrate against the original native archive."),
        ("original L32","N1","2.5 ms","0.445–7.995 s","physical and continuum accuracy","Approved observable limits and independent spatial, temporal and validation evidence.")]:
        rows.append(row(origin("DFG cylinder",mesh,arm,dt),interval,0,quantity,"original native FE archive" if arm=="Nstar" else "mesh-converged and physical reference",
                        "stronger qualification","validated common-domain FE integration" if arm=="Nstar" else "application-defined uncertainty budget","open","BLOCKED" if arm=="Nstar" else "DEFERRED",
                        "cylinder/matched_sources.json" if arm=="Nstar" else "cylinder/internal.csv","none for this claim",need))
    return rows


def coarse_history(files, angle, mesh):
    prefix = [p for p in json.loads(files["naca/prefix_sources.json"]) if p["angle"] == angle]
    first, restart = sorted(prefix, key=lambda p:p["manifest"]["start"])
    require(first["files"]["step_0012.npz"] == restart["manifest"]["restart_parent_sha256"]
            and first["files"]["step_0016.npz"] == restart["files"]["step_0016.npz"], "NACA prefix")
    seed = restart["files"]["step_0048.npz"]
    reachable = {(48, seed, None)}
    for s in sorted(json.loads(files["naca/coverage.json"]), key=lambda s:s["start"]):
        if s["identity"][1] != mesh or s["start"] < 49:
            continue
        p = s["parent"]
        if (s["start"]-1, p["checkpoint_sha256"], p.get("seal_sha256")) in reachable and p["step"] == s["start"]-1:
            reachable.add((s["end"], s["checkpoint"], s["checkpoint_seal"]))
    require(len({cp for end, cp, seal in reachable if end == 2000}) == 1, "Missing or conflicting NACA endpoint")
    source = f"naca/linked-{angle}-20ms.csv"
    data = csv_rows(files[source])
    require([int(r["step"]) for r in data] == list(range(1,2001))
            and all(abs(float(r["time"])-int(r["step"])*.02)<1e-12 for r in data), source)
    return source, data


def naca_rows(files):
    rows = []
    for angle in (0,8):
        contract = json.loads(files[f"receipts/naca_{angle}_contract.json"])
        mesh = contract["mesh_sha256"]
        context = origin(f"NACA {angle}°", "graded "+mesh, "Nstar", "20 ms")
        source, data = coarse_history(files, angle, mesh)
        rows.append(row(context,"0.02–40 s",len(data),"signed load trajectory","linked steps 1–2000",
                        "trajectory execution","complete grid and linked step-48 seed","2000 accepted steps",
                        "PASS",source,"finite-horizon transient study","continued after rest prefix"))
        loads = [dict(diagnostics={"time_s":float(r["time"])},load={q:float(r[q]) for q in ("drag","lift","moment")}) for r in data]
        stats = stationarity(loads)
        for q, s in stats["statistics"].items():
            mean1, mean2 = s["mean"]
            amp1, amp2 = s["peak_to_peak"]
            drift = abs(mean2-mean1)
            rows.append(row(context,"(36,38] vs (38,40] s",200,q,"consecutive 100-sample windows",
                            "late stationarity screen","Stage 3B absolute mean drift and both peak-to-peak amplitudes <=0.001",
                            f"means {mean1:.8f}, {mean2:.8f}; drift {drift:.8f}; amplitudes {amp1:.8f}, {amp2:.8f}",
                            "PASS" if max(drift,amp1,amp2)<=.001 else "FAIL",source,
                            "individual coefficient drift screen","steady polar unresolved","absolute coefficient units"))
        rows.append(row(context,"4–40 s",sum(float(r["time"])>=4 for r in data),"lift cycle intervals","successive upcrossings",
                        "periodic regime","Stage 3B five settled cycles, amplitude and mean checks",
                        f"{len(stats['periods'])} candidate intervals","BLOCKED",source,"transient history",
                        "Need a longer signed record with five settled cycles."))
        rows.append(row(context,"through 40 s",0,"spatial/domain sensitivity","same physical case on controlled grid/domain",
                        "mesh/domain qualification","independently controlled comparison","open","BLOCKED",
                        f"receipts/naca_{angle}_contract.json","single-grid study","Need one matched mesh or domain control and application tolerances."))
        if angle == 0:
            rows.append(row(context,"through 40 s",0,"timestep sensitivity","same mesh at 10 ms",
                            "temporal sensitivity","aligned fine/coarse histories","open","BLOCKED",source,
                            "20 ms trajectory only","Need matched 0° 10 ms signed loads; set absolute small-load floors."))
            continue
        fine = dict(context,timestep="10 ms")
        rows.append(row(fine,"0.01–40 s",4000,"fine trajectory","from-rest linked endpoint seals",
                        "trajectory execution","65 linked segments to step 4000","4000 fine steps","PASS","returned_sources.json",
                        "full from-rest fine trajectory through t=40","raw fields omitted in compact return"))
        for r in csv_rows(files["naca/returned_temporal.csv"]):
            interval = r["start_s"]+"–"+r["end_s"]+" s"
            pair = dict(context,timestep="10 vs 20 ms")
            for q in ("drag","lift","moment"):
                rows.append(row(pair,interval,int(r["count"]),q,"fine minus coarse signed coefficient",
                                "matched load coverage",f"{r['count']} common load timestamps",
                                f"{float(r[q+'_rms']):.8g} absolute RMS; {float(r[q+'_percent_fine_RMS']):.5f}%",
                                "PASS","naca/returned_temporal.csv","finite-horizon timestep comparison",
                                "application accuracy open","RMS of respective fine coefficient on same interval"))
            if int(r["count"]) == 25:
                for q,key in [("velocity","velocity_receipt_l2_rms"),("pressure","pressure_receipt_l2_rms"),("surface Cp","surface_Cp_rms")]:
                    rows.append(row(pair,interval,25,q,"10 ms vs 20 ms",
                                    "receipt-backed window coverage","25 common physical times",
                                    f"{float(r[key]):.8g} absolute RMS","PASS","naca/returned_temporal.csv",
                                    "windowed timestep comparison","Independent replay needs native u,p or tagged Cp samples.",
                                    "absolute spatial FE L2, then time RMS" if q!="surface Cp" else "coordinate-matched surface Cp RMS"))
    return rows


def view(title, intro, rows):
    lines = [f"# {title}", "", intro, "", "| Case and arm | Interval | Samples | Quantity | Comparator | Measured | Decision scope and criterion |",
             "|---|---|---:|---|---|---|---|"]
    for r in rows:
        cells = [r["family"]+" "+(r["mesh"].split(" ")[0] if r["family"].startswith("NACA") else r["mesh"])+" "+r["solver_arm"]+" ("+r["timestep"]+")",r["interval"],r["samples"],r["quantity"],r["comparator"],r["measured"],r["status"]+" — "+r["scope"]+". "+r["criterion"]]
        lines.append("| "+" | ".join(str(v).replace("|",r"\|") for v in cells)+" |")
    return "\n".join(lines)+"\n"


def build(closeout, separate, benchmark_file, regression, out):
    files = records(closeout, separate)
    benchmark = csv_rows(benchmark_file.read_bytes())
    expected = csv_rows(files["cylinder/external.csv"])
    require([{k:r[k] for k in expected[0]} for r in benchmark] == expected, "External replay mismatch")
    cpu = component_rows(files)
    cyl = cylinder_rows(files, benchmark)
    nac = naca_rows(files)
    test = json.loads(regression.read_bytes())
    software_pass = (test["collection_reconciled"] and test["exit_code"] == test["mesh_exit_code"] == test["failed"] == 0
                     and test["passed"] + test["skipped"] == test["collected"])
    require((test["status"] == "PASS") == software_pass, "Inconsistent CPU regression verdict")
    software = row(origin("Software","CPU test environment","pytest","n/a"),"integration revision",test["collected"],
                   "repository CPU regression","collected pytest IDs","CPU regression with explicit skips",
                   "every collected ID accounted for; exit zero; mesh demo passed",
                   f"{test['passed']} passed, {test['skipped']} skipped, {test['failed']} failed",
                   test["status"],"regression/summary.json","CPU verification","See test report for optional and real-device skips.")
    all_rows = cpu+cyl+nac+[software]
    out.mkdir(parents=True,exist_ok=True)
    for r in all_rows:
        source = r["evidence"]
        payload = benchmark_file.read_bytes() if source=="benchmark.csv" else regression.read_bytes() if source=="regression/summary.json" else files[source]
        r["evidence_sha256"] = hashlib.sha256(payload).hexdigest()
        if source.startswith("receipts/") or source.endswith("_summary.json") or "SUMMARY.json" in source:
            basis = "receipt-backed"
        elif source == "cylinder/returned_ng.csv" or r["scope"] == "receipt-backed window coverage":
            basis = "receipt-backed contributions or scores"
        elif source == "benchmark.csv":
            basis = "public signed histories rescored"
        elif source == "returned_sources.json":
            basis = "returned chain verified"
        elif source.startswith("naca/linked-") or source in ("cylinder/r1_vs_original.csv", "naca/returned_temporal.csv", "cylinder/returned_r1_archive.csv"):
            basis = "signed histories checked locally"
        elif source == "cylinder/internal.csv":
            basis = "paired signed rows and receipt-backed FE norms"
        else:
            basis = "verified source record"
        r["evidence_basis"] = basis
    with (out/"status.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=all_rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    intro = ("Retain the Re=1000 finite-horizon transient study. Both 20 ms histories include the linked from-rest prefix and step-48 "
             "continuation. Positive incidence is clockwise. The unit-chord case uses a four-unit ramp, natural outlet, symmetric-stress "
             "drag and lift, and counterclockwise moment about the rotated quarter chord. Cp uses the outlet pressure datum and "
             "one-half freestream speed squared. The 8° fine trajectory starts from rest; all three field windows belong to that trajectory. "
             "The 2,000 signed 8° load pairs use fine minus coarse, and each percent RMS is normalized by its own fine-history RMS. "
             "The field and surface scores are receipt-backed. Velocity and pressure use the absolute spatial FE L2 norm on the "
             "common P2/P1 mesh, then RMS over the 25 timestamps. Cp uses verified common surface coordinates. A local raw replay "
             "requires the native fields or tagged surface samples for those windows. No 0° fine control was supplied. "
             "Stationarity uses the original 0.001 absolute coefficient screen. The transient evidence leaves steady coefficients, a static "
             "polar and settled frequency open. The signed 0° lift is " +
             ", ".join(f"{float(csv_rows(files['naca/linked-0-20ms.csv'])[i-1]['lift']):.6f} at t={i*.02:g}" for i in (1000,2000)) +
             ". Signed coarse histories and step-12/16/48 hashes are in naca/linked-*-20ms.csv and naca/prefix_sources.json in the closeout.")
    (out/"NACA.md").write_text(view("NACA 0012 qualification",intro,nac))
    (out/"CPU.md").write_text(view("Stage 3C CPU decision",
        "Backend selection is closed. Adopt CPU. The six final receipts at 3b8b001 use real FP64, one BLAS thread, an Intel Xeon at "
        "2.00 GHz and a Tesla T4 with 15,636,037,632 bytes VRAM. The mixed operator uses right-preconditioned GMRES, three velocity "
        "Jacobi updates and a diagonal-velocity Schur approximation. Keep the direct CPU consistent-P2-mass projection. "
        "The earlier missing-libcublas receipt in receipts/Stage3C_CPU_Results.zip records a separate environment. "
        "Whole-timestep GPU performance and autonomous GPU validation are deferred. See [workload timings](PERFORMANCE.md).",cpu))
    summary = ("Release the Re=100 DFG original Level-32 N1, dt=0.0025 s transient benchmark. Allowed uses are reproduction of the "
               "named discretization and comparison of signed drag, lift and front-minus-rear pressure on the scored interval. "
               "Continuum accuracy, physical validation and mesh-independent wake loads require additional evidence. "
               "Internal Level-32 scores start at 0.445 s despite earlier trajectory availability. External data end at 7.9996875 s. "
               "All comparisons use unshifted physical times. FE velocity and pressure are relative to comparator FE norms. "
               "DFG loads and probe percentages use fixed benchmark scales. The historical joint 5% screen includes trace, flux and "
               "weak divergence. Application tolerances are unspecified.\n\n"
               "The independent NGSolve run resumed from verified step 524 and supplied every paired sample at steps 525–1600. "
               "Its field results aggregate receipt-backed FE contributions. Original L16 and R1 Nstar both completed 1,600 steps "
               "from rest. Their 660 oriented boundary facets and estimator contracts agree. Wake peak lift occurs at 6.145 s on R1 "
               "and 6.170 s on the original. Cross-mesh FE discrepancies require R1 native fields with their DOF map.\n\n"
               "Stage 3C adopted CPU. NACA remains a transient study. The software verdict below comes from the current regression record. "
               "Full criteria, denominators, geometry, input digests and limitations accompany each row in [status.csv](status.csv). "
               "See the independent [NACA record](NACA.md), [CPU decision](CPU.md) and [test report](REGRESSION.md).\n\n"
               "The public-only cylinder/review_status.json remains historical. Its NGSolve partial row is superseded for steps 525–1600 "
               "by cylinder/returned_ng.csv; it never established full 1–1600 coverage. Its R1 partial row is superseded by "
               "cylinder/r1_vs_original.csv and cylinder/matched_sources.json. The public-only naca/review_status.json load/Cp rows at "
               "T10, T20 and T40 are superseded by naca/returned_temporal.csv, with raw-data restrictions recorded below. "
               "Both public receipts remain intact in the closeout. The benchmark command scores only the public external observables.")
    selected = [r for r in cyl if (r["scope"]=="external scorer replay" and r["solver_arm"]=="N1" and r["timestep"]=="2.5 ms")
                or r["scope"] in ("historical joint screen","discrete FE metric","stronger qualification","wake timing coverage")
                or (r["mesh"]=="fixed L4 polygon h1/h2" and r["scope"]=="full-window metric screen")
                or (r["comparator"]=="matched original Nstar" and r["quantity"] in SCALES)]
    selected += [r for r in nac if r["quantity"]=="lift" and (r["samples"] in (200,2000))]
    (out/"QUALIFICATION.md").write_text(view("Stage 3 qualification",summary,selected+[software]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("closeout","decision","benchmark_csv","regression_json","out"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    build(a.closeout,a.decision,a.benchmark_csv,a.regression_json,a.out)


if __name__ == "__main__":
    main()
