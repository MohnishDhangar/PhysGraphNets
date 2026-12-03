"""Replay Stage 1 evidence without advancing a PDE."""
import argparse
from pathlib import Path

from physgraph.experiments.stage1_dfg import write_json
from physgraph.experiments.stage1_evidence import ngsolve_checkpoint, precision_audit, rescore_candidate, score_saved_fields


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ngsolve-producer', type=Path)
    mode.add_argument('--sampled', action='store_true')
    mode.add_argument('--float32', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.ngsolve_producer:
        result = ngsolve_checkpoint(args.candidate, args.reference, args.ngsolve_producer)
    elif args.sampled:
        result = score_saved_fields(args.candidate, args.reference)
    elif args.float32:
        result = precision_audit(args.candidate)
    else:
        result = rescore_candidate(args.candidate, args.reference)
    write_json(args.output, result)
