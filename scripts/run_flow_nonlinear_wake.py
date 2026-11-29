"""Run the gated five-arm CPU cylinder convection experiment."""
from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config","archive","prior-probe","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--preflight-only",action="store_true")
    parser.add_argument("--continue-from",type=Path,help="verified prior experiment manifest")
    parser.add_argument("--max-requests",type=int,help="pause after executing this many new requests")
    args = parser.parse_args()
    from physgraph.experiments.flow_nonlinear_wake import run_nonlinear_wake

    manifest = run_nonlinear_wake(args.config,args.archive,args.prior_probe,args.output,
                                 preflight_only=args.preflight_only,continue_from=args.continue_from,
                                 max_requests=args.max_requests)
    status = manifest["metrics"]["status"]
    print(status,flush=True)
    return int(status in ("failed","preflight_failed"))


if __name__=="__main__":
    raise SystemExit(main())
