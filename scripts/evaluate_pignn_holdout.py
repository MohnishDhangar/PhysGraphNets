"""Evaluate frozen PIGNN checkpoints on a checksummed, locked holdout."""
import argparse
from physgraph.experiments.pignn_holdout import evaluate_holdout


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'variant', 'protocol', 'protocol-sha256', 'output'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    result = evaluate_holdout(args.study, args.variant, args.protocol, args.protocol_sha256, args.output)
    print(result['metrics']['status'], result['metrics']['overall'])
