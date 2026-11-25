"""Run one predeclared Round 3-C intervention on the development split."""
import argparse

from physgraph.experiments.pignn_round3_diversity import run_diversity

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--variant',choices=('wider','interleaved','curriculum'),required=True)
    arguments = parser.parse_args()
    result = run_diversity(arguments.config,arguments.archive,arguments.output,variant=arguments.variant)
    print(result['elapsed_seconds'])
