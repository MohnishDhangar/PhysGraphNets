"""Plan, freeze or run the approved scalar Ritz qualification."""
import argparse
from pathlib import Path

from physgraph.experiments.pignn_ritz_holdout import freeze, plan, qualify

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['plan','freeze','evaluate'])
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--archive',required=True,type=Path)
    args = parser.parse_args()
    if args.stage == 'plan':
        plan(args.run)
    elif args.stage == 'freeze':
        record = freeze(args.run,args.archive)
        print(record['status'],len(record['dev_cells']),'development cells')
    else:
        result = qualify(args.run,args.archive)
        print(result['metrics']['status'])
