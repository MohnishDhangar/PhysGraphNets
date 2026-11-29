"""Run bounded DFG N1 timing replication and same-geometry mesh transfer."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    run = actions.add_parser("run")
    run.add_argument("--level",type=int,choices=(8,16),required=True)
    for name in ("config","archive","output"):
        run.add_argument("--"+name,type=Path,required=True)
    run.add_argument("--historical",type=Path)
    run.add_argument("--level8",type=Path)
    run.add_argument("--phase",choices=("preflight","run","plots"),default="run")
    run.add_argument("--max-requests",type=int,choices=range(1,10))
    run.add_argument("--retry-interruption",action="store_true")
    worker = actions.add_parser("worker")
    worker.add_argument("job",type=Path)
    args = parser.parse_args()
    from physgraph.experiments.flow_n1_m3 import run_controller, run_worker

    if args.action=="worker":
        return run_worker(args.job)
    params = vars(args)
    params.pop("action")
    if args.level==16 and args.level8 is None:
        parser.error("level 16 requires the level-8 replication manifest")
    result = run_controller(**params)
    print(result["status"],flush=True)
    successful = {"paused_after_request_limit","preflight_complete","level8_gate_passed",
                  "level16_pair_complete","requests_complete"}
    return int(result["status"] not in successful and args.phase!="plots")


if __name__=="__main__":
    raise SystemExit(main())
