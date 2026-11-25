"""Run a sequential five-seed validation ablation from JSON."""
import argparse
import json
from physgraph.experiments.pignn_study import run_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with open(args.config) as stream:
        config = json.load(stream)
    result = run_study(config, args.output)
    print(json.dumps(result['metrics']['summaries'], indent=2))


if __name__ == '__main__':
    main()
