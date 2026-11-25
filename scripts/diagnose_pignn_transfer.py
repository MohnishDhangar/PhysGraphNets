"""Audit frozen PIGNN correction stages without tuning on holdout results."""
import argparse
from physgraph.experiments.pignn_forensics import transfer_postmortem


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'variant', 'protocol', 'output'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    report = transfer_postmortem(args.study, args.variant, args.protocol, args.output)
    print('Recorded', len(report['metrics']['rows']), 'fixed-stage diagnostics')
