"""Measure the memory of native level-16 profile windows."""
from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("plan","config","archive","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--prior",action="append",type=Path,required=True)
    parser.add_argument("--max-requests",type=int,choices=range(1,9),default=1)
    args = parser.parse_args()
    from physgraph.experiments.flow_m3_memory import run_profiles

    state = run_profiles(args.plan,args.config,args.archive,args.prior,args.output,args.max_requests)
    print(state["status"],flush=True)
    return int(state["status"] not in ("diagnostic_complete","paused_after_request_limit"))


if __name__ == "__main__":
    raise SystemExit(main())
