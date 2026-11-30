"""Run the bounded current-system CPU diagnostic without fitting weights."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m5 import no_training


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--registry",type=Path,required=True)
    options = parser.parse_args()
    print(no_training(options.output,options.registry)["status"])


if __name__=="__main__":
    main()
