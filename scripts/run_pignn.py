"""Run a scalar CPU PIGNN development experiment from an immutable JSON config."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from physgraph.experiments.pignn import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or Path('outputs/pignn')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    result = run(json.loads(args.config.read_text()), output)
    print(json.dumps({'output': str(output), 'metrics': result['metrics']}, indent=2))


if __name__ == '__main__':
    main()
