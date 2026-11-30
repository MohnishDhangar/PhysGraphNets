"""Run the sealed, separately metered M4 memory diagnostic."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4_memory_forensics import launch


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("level16","level32"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args()
    raise SystemExit(launch(args.profile,args.output,args.authorization))
