"""Audit the pinned M1 and coarse closure experiments on CPU."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "archive-root", "fixture-root", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--native-refit-from", type=Path,
                        help="run the native-history follow-up using a completed audit manifest")
    args = parser.parse_args()
    if args.native_refit_from is not None:
        from physgraph.experiments.flow_audit_native_refit import run_native_refit

        result = run_native_refit(args.config, args.native_refit_from, args.archive_root, args.fixture_root, args.output)
        print(result["metrics"]["status"])
        return int(result["metrics"]["status"] not in ("native_refit_complete", "skipped_oracle_or_latency_gate"))
    from physgraph.experiments.flow_failure_audit import run_flow_failure_audit

    results = run_flow_failure_audit(args.config,args.archive_root,args.fixture_root,args.output)
    print(results["metrics"]["status"])
    return int(results["metrics"]["status"] != "audit_complete")


if __name__ == "__main__":
    raise SystemExit(main())
