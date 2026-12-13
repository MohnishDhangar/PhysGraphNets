"""Orchestrate offline controls. All outputs must go into fresh directories."""

from argparse import ArgumentParser
from pathlib import Path

from .compatibility import inspect_checkout
from .experiments import cpu_experiment, historical_experiment, mesh_experiment
from .records import write_json


def main():
    p = ArgumentParser()
    actions = p.add_subparsers(dest="study", required=True)
    for name in ["meshes", "history", "cpu", "compatibility"]:
        a = actions.add_parser(name)
        a.add_argument("output", type=Path)
        if name == "compatibility":
            a.add_argument("--campaign")
        if name == "meshes":
            a.add_argument("--gmsh", default="gmsh")
        if name == "history":
            a.add_argument("--work", required=True, type=Path)
    args = p.parse_args()
    if args.study == "meshes":
        mesh_experiment(args.output, args.gmsh)
    elif args.study == "history":
        historical_experiment(args.output, args.work)
    elif args.study == "compatibility":
        write_json(args.output, inspect_checkout(args.campaign))
    else:
        cpu_experiment(args.output)


if __name__ == "__main__":
    main()
