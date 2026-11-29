"""Run the locked pressure-lift and wake-phase experiment."""
import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("config","archive","previous","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--diagnostics-dir",type=Path,
                        help="advance one autonomous natural candidate if the local gate passed")
    parser.add_argument("--autonomous-dir",type=Path,help="run matching Newton control after a passing autonomous result")
    parser.add_argument("--convection-only",action="store_true",
                        help="compare convection residuals on archived states without evolving a trajectory")
    args=parser.parse_args()
    from physgraph.experiments.flow_pressure_lift import run_pressure_lift

    report=run_pressure_lift(args.config,args.archive,args.previous,args.output,args.diagnostics_dir,args.autonomous_dir,
                             convection_only=args.convection_only)
    status=report["metrics"]["status"]
    print(status)
    return int(status not in ("diagnostics_complete","autonomous_complete","no_autonomous_candidate","paired_complete",
                              "convection_diagnostic_complete"))


if __name__=="__main__":
    raise SystemExit(main())
