"""Replay the repository's frozen DFG reference verification."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.flow_m3_reference import CONFIG, verify_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    settings = json.loads((CONFIG / 'flow_n1_m3_level16.json').read_text())
    print(json.dumps(verify_reference(settings, args.reference), indent=2))


if __name__ == '__main__':
    main()
