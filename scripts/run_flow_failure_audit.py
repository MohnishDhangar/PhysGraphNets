"""Audit the pinned M1 and coarse closure experiments on CPU."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "archive-root", "fixture-root", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_failure_audit import run_flow_failure_audit

    results = run_flow_failure_audit(args.config,args.archive_root,args.fixture_root,args.output)
    print(results["metrics"]["status"])
    return int(results["metrics"]["status"] != "audit_complete")


if __name__ == "__main__":
    raise SystemExit(main())
