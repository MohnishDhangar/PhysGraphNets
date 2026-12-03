"""Orchestrate a bounded frozen DFG experiment or its offline output stage."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.stage1_dfg import compare, integrate, postprocess, setup_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('integrated', 'integration', 'postprocess', 'compare', 'setup'))
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.mode == 'compare':
        result = compare(args.input, args.output)
        print(json.dumps(result, indent=2))
        return 0 if all(value for key, value in result.items() if key.endswith('_match')) else 1
    spec = json.loads(args.input.read_text())
    if args.mode == 'postprocess':
        return 0 if postprocess(spec, args.output) else 1
    if args.mode == 'setup':
        return 0 if setup_only(spec, args.output) else 1
    args.output.mkdir(parents=True)
    return 0 if integrate(spec, args.output, deferred=args.mode == 'integration') else 1


if __name__ == '__main__':
    raise SystemExit(main())
