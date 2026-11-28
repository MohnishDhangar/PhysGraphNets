#!/usr/bin/env python3
"""Build the native heated-channel coarse/fine viewer fixture."""
import argparse

from physgraph.io.viewer_fixture import build_channel_viewer_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = build_channel_viewer_fixture(args.study, args.output)
    print(f"Verified fixture at {args.output}/manifest.json. {result['validation']}")


if __name__ == '__main__':
    main()
