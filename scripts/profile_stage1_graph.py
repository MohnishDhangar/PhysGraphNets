"""Profile an untrained DFG graph without changing solver or training state."""
import argparse
from pathlib import Path

from physgraph.experiments.stage1_dfg import write_json
from physgraph.profiling.stage1_graph import profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level', type=int, default=16)
    parser.add_argument('--width', type=int, choices=(8,16), default=16)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, profile(args.level, args.width, args.device, args.repeats, args.threads))
