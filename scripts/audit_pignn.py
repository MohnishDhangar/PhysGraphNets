"""Audit saved PIGNN checkpoints without retraining or modifying them."""
import argparse
from physgraph.experiments.pignn_forensics import forensic_audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = forensic_audit(args.baseline, args.output)
    print('Audited', len(report['metrics']['rows']), 'checkpoint/instance rows')
