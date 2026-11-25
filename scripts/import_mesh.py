"""Validate an external JSON or ASCII Gmsh 2.2 mesh and export schema 1 JSON."""
import argparse
import json
from physgraph.io.mesh_import import load_mesh, save_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('--output', required=True)
    parser.add_argument('--orient', action='store_true')
    args = parser.parse_args()
    imported = load_mesh(args.input, orient=args.orient)
    save_mesh(args.output, imported)
    print(json.dumps({'quality': imported.quality, 'source_sha256': imported.source_sha256}, indent=2))


if __name__ == '__main__':
    main()
