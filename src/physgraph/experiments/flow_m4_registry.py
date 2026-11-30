"""Verify and register the immutable evidence carried from M3 into M4."""
import hashlib
import math
from pathlib import Path
import subprocess

from physgraph.experiments.flow_m3_cold_study import verify
from physgraph.experiments.flow_m3_reference import FROZEN, ROOT, SCREEN, frozen_settings, verify_reference
from physgraph.experiments.flow_n1_m3 import _atomic, _configuration, _json, _validate_steps
from physgraph.experiments.flow_reference import _verified
from physgraph.io.flow_archive import FlowArchive
from physgraph.profiling.flow_linear import file_sha256

BASE = "4cd3f7904206628b677f1de456ffd40e6307ebe0"
MEASURED = "e074e7d763f3e4ab8d6a551ff7dcc5f4a355946e"
MEASURED_SOURCE = "7130548ce6cafba93164029707394342134bb2fced2cbf01aceb4a5aeb609d08"
PAIR_INDEX = "cef1f7a8942103ab515df60b41bca073506d2d984f96066b24a98bb4d3ed6da9"
LEVEL8_MANIFEST = "d443de6a45a9eccf11c47e9f674e4aca673d3fd63e186c6d3a7ee2fd94ae4077"
OSEEN_AUDIT = "8088d6b85daba90d2e751d2481acaaec825204ac4f803e588ee4f20f555b91a6"


def _git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def _source_at(directory, revision, expected):
    files = expected["source_hash_files"]
    # Measure the committed bytes, independent of the state of any saved worktree.
    digest = hashlib.sha256()
    common = Path(_git(directory, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    with subprocess.Popen(["git", "--git-dir", str(common), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for name in files:
            git.stdin.write(f"{revision}:{name}\n".encode())
            git.stdin.flush()
            header = git.stdout.readline().split()
            if len(header) != 3 or header[1] != b"blob":
                raise ValueError(f"missing historical source file {name}")
            data = git.stdout.read(int(header[2]))
            if git.stdout.read(1) != b"\n":
                raise ValueError("incomplete historical Git object")
            digest.update(name.encode() + b"\0" + data + b"\0")
        git.stdin.close()
        if git.wait():
            raise ValueError("historical Git source read failed")
    if digest.hexdigest() != expected["source_sha256"] or expected["git_dirty"] is not False:
        raise ValueError(f"historical measurement source mismatch at {revision}")


def _index(directory, digest):
    entries = _json(verify(directory / "artifact_hashes.json", digest))
    for name, checksum in entries.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("artifact index escapes historical run directory")
        verify(path, checksum)


def _registered_attempt(study, item, context):
    result = item | context
    if "dir" not in item:
        return result
    directory = study / item["dir"]
    result["artifact_directory"] = str(directory)
    if "result_sha256" not in item:
        result["retained_files"] = {p.name: file_sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}
        return result
    request = _json(verify(directory / "request.json", item["result_sha256"]))
    job = _json(directory / "job.json")
    for name, checksum in (("archive", "sha256"), ("checkpoint", "checkpoint_sha256")):
        verify(directory / request[name], request[checksum])
    if request["status"] == "completed":
        _validate_steps(request, job, .005)
    score = request.get("independent_scores")
    if "offline_scores_sha256" in item:
        offline = _json(verify(directory / "offline_scores.json", item["offline_scores_sha256"]))
        score = offline["independent_scores"]
    if item.get("accuracy_passed") is True and not (score and all(s["accuracy_passed"] for s in score)):
        raise ValueError("historical accuracy decision cannot be reproduced from retained scores")
    result.update(request_revision=request["revision"], request_source_sha256=request["source_sha256"],
                  runtime=request["runtime"], history=request["history"], independent_scores=score,
                  checkpoint_sha256=request["checkpoint_sha256"], native_fields_sha256=request["sha256"])
    return result


def _context(level, manifest, reference, protocol, replay_command):
    return dict(level=level, timestep_s=.005, mesh_sha256=reference["mesh_sha256"],
                velocity_dofs=reference["velocity_dofs"], pressure_dofs=reference["pressure_dofs"],
                reference_sha256=reference["archive_sha256"], protocol_sha256=protocol,
                screen_sha256=SCREEN, solver_protocol_sha256=FROZEN,
                source=manifest["source"], replay_command=replay_command)


def pilot_inventory(repository):
    paths = sorted((repository / "outputs").glob("dfg_increment_*/pilot_level32/trajectory"))
    paths.append(repository / "outputs/flow_acceleration_cpu_20261128/level32_startup_mumps/trajectory")
    entries = []
    for path in paths:
        archive = FlowArchive(path)
        for _ in archive.iter_segments():
            pass
        contract = archive.index["contract"]
        entries.append(dict(path=str(path), index_sha256=file_sha256(path / "index.json"),
                            dt=contract["dt"], completed_steps=archive.completed_steps,
                            final_time_s=contract["dt"] * archive.completed_steps,
                            solver=contract["linear_backend"], scheme=contract["scheme"]))
    return entries


def register_baseline(output, repository=ROOT.parents[1]):
    research = ROOT.parent
    records = research / "flow-n1-m3/outputs"
    sealed = research / "flow-n1-m3-resource-replay"
    cold = research / "flow-n1-m3-cold-stream"
    pair_root = cold / "outputs/level16_cold_pair.kvduC6"
    level8_root = records / "n1_m3_level8.HCBch9"
    admission_root = cold / "outputs/level16_cold_stream.yasmGa"
    archives = repository / "outputs/cylinder_full_qualification_20261112"
    audit_root = repository / "outputs/flow_acceleration_cpu_20261128"
    config = ROOT / "configs/experiments"

    if (_git(cold, "rev-parse", "feature/flow-n1-m3-cold-stream") != BASE
            or _git(cold, "rev-parse", BASE + "^") != MEASURED
            or _git(cold, "diff", "--name-only", MEASURED, BASE, "--", "src", "scripts", "configs", "tests")):
        raise ValueError("M3 branch tip or measured source identity changed")
    _git(ROOT, "merge-base", "--is-ancestor", BASE, "HEAD")
    frozen_settings()
    cfg8, hash8 = _configuration(config / "flow_n1_m3_level8.json", 8)
    cfg16, hash16 = _configuration(config / "flow_n1_m3_level16.json", 16)
    plan_path = config / "flow_n1_m3_level16_cold_stream.json"
    extension_path = config / "flow_n1_m3_level16_cold_pair.json"
    for path in (plan_path, extension_path):
        _verified(path, path.with_suffix(".sha256").read_text().split()[0])
    plan, extension = map(_json, (plan_path, extension_path))
    plan_hash, extension_hash = map(file_sha256, (plan_path, extension_path))

    _index(pair_root, PAIR_INDEX)
    _index(admission_root, extension["previous_artifact_index_sha256"])
    level8 = _json(verify(level8_root / "study/manifest.json", LEVEL8_MANIFEST))
    gate = _json(verify(level8_root / "level8_gate.json", plan["level8_gate_sha256"]))
    level16 = _json(pair_root / "study/manifest.json")
    admission = _json(verify(admission_root / "study/manifest.json", extension["previous_admission_sha256"]))
    _source_at(sealed, plan["sealed_revision"], gate["source"])
    _source_at(cold, MEASURED, level16["source"])
    if (not gate["gate"]["passed"] or gate["gate"] != level8["gate"]
            or gate["source_sha256"] != plan["sealed_source_sha256"]
            or level8["protocol_sha256"] != hash8 or level16["identities"]["protocol_sha256"] != hash16
            or level16["plan_sha256"] != plan_hash or level16["pair_extension"]["protocol_sha256"] != extension_hash
            or level16["source"]["code_revision"] != MEASURED
            or level16["source_sha256"] != MEASURED_SOURCE or level16["status"] != "pair_complete"):
        raise ValueError("M3 scientific gate or protocol identity mismatch")

    ref8 = verify_reference(cfg8, archives / "level8_dt0.005/trajectory.npz")
    ref16 = verify_reference(cfg16, archives / "level16_dt0.005/trajectory.npz")
    if any(ref["mesh_sha256"] != saved["reference"]["mesh_sha256"]
           for ref, saved in ((ref8, level8), (ref16, level16))):
        raise ValueError("historical reference mesh mismatch")

    prior_paths = [records / "n1_m3_level16.XitwLf/study/manifest.json",
                   sealed / "outputs/n1_m3_level16_continuation.nBSACR/study/manifest.json",
                   records / "level16_memory_diagnostic.24OLbl/study/manifest.json",
                   records / "level16_memory_diagnostic.nGwWbG/study/manifest.json"]
    prior = [(path, _json(verify(path, checksum))) for path, checksum in
             zip(prior_paths, [*plan["stopped_manifests_sha256"], plan["diagnostic_profiles_sha256"]], strict=True)]
    prior.append((admission_root / "study/manifest.json", admission))
    reduced = [{k: item[k] for k in ("key", "status", "charged_s")}
               for _, previous in prior for item in previous["attempts"]]
    ledger = level16["ledger"]
    previous_spent = sum(row["charged_s"] for row in reduced)
    new_spent = sum(row["charged_s"] for row in level16["attempts"])
    if (reduced != level16["prior"] or not math.isclose(previous_spent, ledger["prior_charged_s"])
            or not math.isclose(new_spent, ledger["new_charged_s"])
            or not math.isclose(previous_spent + new_spent, ledger["total_charged_s"])
            or not math.isclose(ledger["allocation_s"] - previous_spent - new_spent, ledger["remaining_s"])
            or [a["arm"] for a in level16["attempts"]] != extension["pair_order"]):
        raise ValueError("historical resource ledger does not reconcile")
    for number, order in enumerate(cfg8["pair_order"], 1):
        pair = gate["gate"]["pairs"][number - 1]
        observed = [a["arm"] for a in level8["attempts"] if a.get("pair") == number and a["status"] == "completed"]
        if pair["order"] != order or observed != order:
            raise ValueError("sealed level-8 run order mismatch")
    command8 = dict(worktree=str(cold), revision=BASE,
                    instructions="docs/validation/26_flow_n1_m3_timing_and_transfer.md",
                    offline_audit="scripts/run_flow_m4.py registry --output outputs/m4-baseline/registry.json")
    command16 = dict(worktree=str(cold), revision=MEASURED,
                     instructions="docs/validation/30_flow_n1_m3_level16_cold_pair.md",
                     offline_audit="scripts/run_flow_m4.py registry --output outputs/m4-baseline/registry.json")
    contexts = {8: _context(8, level8, ref8, hash8, command8),
                16: _context(16, level16, ref16, hash16, command16)}
    attempts8 = [_registered_attempt(level8_root / "study", a, contexts[8]) for a in level8["attempts"]]
    attempts16 = [_registered_attempt(pair_root / "study", a, contexts[16]) for a in level16["attempts"]]
    historical = []
    for path, previous in prior:
        source = previous.get("source", {})
        identity = contexts[16] | dict(source=source, controller_manifest_sha256=file_sha256(path))
        historical.extend(_registered_attempt(path.parent, a, identity) for a in previous["attempts"])
    oseen = _json(verify(audit_root / "oseen_scalar_level32_full_audit.json", OSEEN_AUDIT))
    seconds = oseen["metrics"]["measured_writer_elapsed_s"]
    registry = dict(schema=1, stage="M4-0", base_revision=BASE, measured_revision=MEASURED,
                    measured_source_sha256=MEASURED_SOURCE, pair_index_sha256=PAIR_INDEX,
                    gate_sha256=plan["level8_gate_sha256"], pair_extension_sha256=extension_hash,
                    references={"8": ref8, "16": ref16},
                    level8=dict(pairs=gate["gate"]["pairs"], charged_s=level8["used_s"], attempts=attempts8),
                    level16=dict(pair=level16["pair"], order=extension["pair_order"], attempts=attempts16,
                                 historical_attempts=historical, ledger=ledger, forecast=level16["gate"]),
                    development_comparator=dict(method="scalar Oseen", elapsed_s=seconds,
                                                audit_sha256=OSEEN_AUDIT, qualified_replacement=False),
                    level32_pilots=pilot_inventory(repository), carried_authorization_s=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic(output, registry)
    return registry
