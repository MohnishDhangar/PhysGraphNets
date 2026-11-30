"""Replay the versioned bounded-memory level-16 cold-request protocol."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m3_cold_study import run_offline, run_study
from physgraph.experiments.flow_n1_m3 import _json


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    study = actions.add_parser("study")
    for arg in ("sealed","gate","archive","level8-archive","level8-study","profiles","output"):
        study.add_argument("--"+arg,type=lambda name:Path(name).resolve(),required=True)
    study.add_argument("--stopped",type=lambda name:Path(name).resolve(),nargs=3,required=True)
    study.add_argument("--admission",type=lambda name:Path(name).resolve())
    worker = actions.add_parser("offline")
    worker.add_argument("job",type=Path)
    args = vars(parser.parse_args())
    if args.pop("action") == "offline":
        run_offline(_json(args["job"]))
    else:
        print(run_study(**args)["status"])


if __name__ == "__main__":
    main()
