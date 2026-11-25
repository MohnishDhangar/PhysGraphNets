"""Run a committed, development-only scalar PIGNN research stage."""
import argparse
from physgraph.experiments.pignn_research import run_research

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('budget', 'diagnostics', 'hypotheses'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--history')
    parser.add_argument('--diagnosis')
    args = parser.parse_args()
    print(run_research(args.stage, args.config, args.output, history=args.history, diagnosis=args.diagnosis))
