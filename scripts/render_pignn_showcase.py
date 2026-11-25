"""Render checked development evidence from a frozen input receipt."""
import argparse
from physgraph.visualization.pignn_showcase import render

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    print(render(args.receipt,args.output))
