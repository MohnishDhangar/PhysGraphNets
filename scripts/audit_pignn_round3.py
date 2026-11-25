"""Replay archived scalar-PIGNN evidence and audit spectral and solver integrity."""
import argparse

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.experiments.pignn_round3_integrity import audit

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    with cpu_runtime(1):
        result = audit(args.config,args.archive,args.output)
    print(result['elapsed_seconds'])
