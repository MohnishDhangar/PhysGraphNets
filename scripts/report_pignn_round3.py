"""Verify archived Round 3 runs and export development tables and a figure."""
import argparse
import json

from physgraph.experiments.pignn_round3_report import export_round3

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','output','checksums'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    print(json.dumps(export_round3(args.run,args.output,args.checksums),indent=2))
