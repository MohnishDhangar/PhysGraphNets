"""Read-only source inventory. Neither a branch tip nor a matching diff proves execution."""

import json
import re
import subprocess
from pathlib import Path

from .geometry import check, digest
from .records import sha

BASE = "cb5828d83f6eac927233017adc4b6a78286c1b4f"
ROADMAP = "9837449e64960faef480147aaae8e70173d0295d"
B2 = "refs/remotes/origin/research/phase-b2-numerical-campaign"
DOC = "docs/numerical-foundation-phase-a-b"


def _git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def _sha(value):
    check(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value),
        "supply a full local commit SHA",
    )
    check(_git("rev-parse", "--verify", value + "^{commit}") == value, "unknown commit")
    return value


def inspect_checkout(campaign=None):
    def frozen(name):
        return json.loads(_git("show", f"{BASE}:{DOC}/{name}.json"))

    delivery = frozen("delivery_manifest")
    resolved = frozen("F32-H1-resolved")
    native = {f"src/physgraph/{p}": h for p, h in resolved["source"].items()}
    check(
        resolved["source"] == frozen("R32-H1-resolved")["source"],
        "A/B solver bindings differ",
    )
    paths = delivery["sha256"] | native
    check(
        all(sha(Path(p)) == h for p, h in paths.items()), "local frozen source mismatch"
    )
    candidate = subprocess.run(
        ["git", "show-ref", "--hash", "--verify", B2],
        capture_output=True,
        text=True,
        check=False,
    )
    tip = candidate.stdout.strip() or None

    def changes(target):
        return _git(
            "diff", "--name-status", BASE, _sha(target), "--", *sorted(paths), DOC
        ).splitlines()

    result = dict(
        schema="c0-source-comparison/1",
        base=BASE,
        roadmap=ROADMAP,
        ab_implementation=frozen("experiment_manifest")["implementation_revision"],
        ab_runtime_source_id=digest(resolved["source"]),
        ab_source_count=len(native),
        delivery_count=len(delivery["sha256"]),
        ab_historical_package=frozen("notebook_validation")["study"],
        ab_current_changes=changes(_git("rev-parse", "HEAD")),
        campaign_ref=B2,
        campaign_tip=tip,
        supplied_commit=campaign,
        execution_binding="UNVERIFIED",
        policy_change=False,
    )
    if campaign or tip:
        result["campaign_changes"] = changes(campaign or tip)
    return result
