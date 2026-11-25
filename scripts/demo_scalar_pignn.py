"""Compare an experimental scalar PIGNN and independent FEM on a new mesh."""
import argparse
import json

from physgraph.experiments.pignn_baselines import demo

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--mesh', help='Optional tagged JSON or Gmsh 2.2 mesh matching the manufactured domain and boundary tags')
    parser.add_argument('--case', help='Optional physical instance spec as JSON')
    parser.add_argument('--resolution', type=int, default=9)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = demo(args.checkpoint,args.sha256,args.output,args.resolution,args.mesh,args.case)
    print(json.dumps(result['metrics'], indent=2))
