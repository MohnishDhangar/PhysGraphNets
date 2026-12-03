"""Publish a successful from-rest worker's native spool as lazy field shards."""
import argparse
import json
from pathlib import Path

from physgraph.datasets.native_series import publish
from physgraph.experiments.stage1_dfg import _spool, geometry
from physgraph.profiling.flow_linear import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=Path)
    parser.add_argument('contract', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    run = json.loads((args.worker/'integration.json').read_text())
    contract = json.loads(args.contract.read_text())
    spec = run['spec']
    if (run['summary']['status'] != 'completed' or spec['start'] != 0
            or contract['dt_s'] != spec['dt'] or contract['last_step'] != spec['last']
            or contract['solver']['code_revision'] != run['source']):
        raise ValueError('native spool and dataset contract differ')
    grid = geometry(spec)
    native = _spool(args.worker, grid, 'native', create=False)
    if {p.name: file_sha256(p) for p in native.paths.values()} != run['native']:
        raise ValueError('native source digest mismatch')
    indices = list(range(1, spec['last']+1))
    rows = run['summary']['per_step']
    pairs = ((i,u,p,row) for (i,u,p),row in zip(native.frames(indices),rows,strict=True))
    print(publish(args.destination, grid.space, pairs, contract))


if __name__ == '__main__':
    main()
