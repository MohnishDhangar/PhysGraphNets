#!/usr/bin/env python3
"""Measure where archived DFG refinement differences arise in physical time."""
import argparse

from physgraph.evaluation.dfg_diagnosis import audit_cylinder_refinement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    audit_cylinder_refinement(args.archive, args.output)


if __name__ == '__main__':
    main()
