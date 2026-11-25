"""Run development-only matched reference and neural controls."""
import argparse
from physgraph.experiments.pignn_baselines import compare

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('diagnosis','sha256','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    print(compare(args.diagnosis,args.sha256,args.output)['elapsed_seconds'])
