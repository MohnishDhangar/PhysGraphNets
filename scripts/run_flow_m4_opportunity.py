"""Run the predeclared, separately budgeted level-16 CPU opportunity campaign."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4_opportunity import run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-s", type=int, default=75, choices=range(0,181), metavar="0–180")
    parser.add_argument("--unspent",type=Path)
    arguments = parser.parse_args()
    result = run(arguments.output.resolve(),wait_s=arguments.wait_s,
                 unspent=arguments.unspent.resolve() if arguments.unspent else None)
    print(f"{result['status']}. Charged {result['charged_s']:.3f} s")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
