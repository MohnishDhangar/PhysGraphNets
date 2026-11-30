"""Register evidence and operate the separately allocated M4 stages."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4 import register_baseline, run_stage, score_worker, worker
from physgraph.experiments.flow_m4_reference_generation import generate_reference, reference_worker
from physgraph.experiments.flow_m5_smoke import fit, fit_worker


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    sub.add_parser("registry").add_argument("--output",type=Path,required=True)
    for name in ("preflight","profile","admit","run","score"):
        stage = sub.add_parser(name)
        stage.add_argument("campaign")
        stage.add_argument("--output",type=Path,required=True)
        for option in ("reference","registry","allocation","spatial-reference","temporal-reference"):
            stage.add_argument("--"+option,type=Path)
    reference = sub.add_parser("reference")
    reference.add_argument("target")
    reference.add_argument("--output",type=Path,required=True)
    reference.add_argument("--allocation",type=Path,required=True)
    smoke = sub.add_parser("training-smoke")
    for arg in ("output","allocation","diagnostic"):
        smoke.add_argument("--"+arg,type=Path,required=True)
    for name in ("_worker","_score_worker","_reference_worker","_fit_worker","_opportunity_worker"):
        sub.add_parser(name).add_argument("job",type=Path)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    for name,value in args.items():
        if isinstance(value,Path):
            args[name] = value.resolve()
    if stage=="registry":
        register_baseline(**args)
    elif stage=="reference":
        result = generate_reference(**args)
        print(result["status"])
        return 0 if result["status"] in ("reference_complete","calibration_complete") else 2
    elif stage=="training-smoke":
        result = fit(**args)
        print(result["status"])
        return 0 if result["status"]=="training_smoke_complete" else 2
    elif stage=="_fit_worker":
        fit_worker(args["job"])
    elif stage=="_reference_worker":
        reference_worker(args["job"])
    elif stage=="_opportunity_worker":
        from physgraph.experiments.flow_m4_opportunity import worker as opportunity_worker
        opportunity_worker(args["job"])
    elif stage=="_worker":
        worker(args["job"])
    elif stage=="_score_worker":
        score_worker(args["job"])
    else:
        state = run_stage(stage,**args)
        print(state["status"])
        if state["status"].endswith(("blocked","failed")):
            return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
