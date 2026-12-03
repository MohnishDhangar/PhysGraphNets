"""Record mesh identities and quality for the Stage 1 geometry ladder."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.stage1_dfg import write_json
from physgraph.experiments.stage1_geometry import airfoil_smoke, preflight


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke-angle', type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(args.protocol.read_text())
    result = preflight(protocol) if args.smoke_angle is None else airfoil_smoke(protocol, args.smoke_angle)
    write_json(args.output, result)
