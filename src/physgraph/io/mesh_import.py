"""Versioned mesh interchange and scoped ASCII Gmsh 2.2 ingestion.

Material regions are retained as metadata; discontinuous coefficient integration
is not implemented by the current scalar weak form.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shlex

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.mesh.quality import mesh_quality


@dataclass(frozen=True)
class ImportedMesh:
    mesh: Mesh2D
    material_regions: np.ndarray
    quality: dict
    source_sha256: str


def validate_payload(payload, *, orient=False, source_sha256=''):
    if type(payload.get('schema_version')) is not int or payload.get('schema_version') != 1 or payload.get('artifact') != 'triangular_mesh':
        raise ValueError('unsupported mesh schema')
    nodes = np.asarray(payload['nodes'], dtype=float)
    raw = np.asarray(payload['triangles'])
    edges = np.asarray(payload['boundary_edges'])
    if raw.dtype.kind not in 'iu' or edges.dtype.kind not in 'iu':
        raise ValueError('connectivity must be integer')
    triangles = raw.astype(np.int64, copy=True)
    if nodes.ndim != 2 or nodes.shape[1:] != (2,) or triangles.ndim != 2 or triangles.shape[1:] != (3,):
        raise ValueError('require planar nodes and linear triangles')
    if triangles.size == 0 or np.any(triangles < 0) or np.any(triangles >= len(nodes)):
        raise ValueError('triangle connectivity out of range')
    if orient:
        p = nodes[triangles]
        a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
        clockwise = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0] < 0
        triangles[clockwise] = triangles[clockwise][:, [0, 2, 1]]
    if edges.ndim != 2 or edges.shape[1:] != (2,) or not len(edges) or np.any(edges < 0) or np.any(edges >= len(nodes)):
        raise ValueError('invalid boundary edges')
    boundary = np.zeros(len(nodes), dtype=bool); boundary[edges.flatten()] = True
    tags = np.asarray(payload['boundary_tags'])
    if tags.dtype.kind != 'U':
        raise ValueError('boundary tags must be strings')
    mesh = Mesh2D(nodes, triangles, boundary, edges.astype(np.int64), tags)
    regions = np.asarray(payload.get('material_regions', [0]*len(triangles)))
    if regions.shape != (len(triangles),) or regions.dtype.kind not in 'iu' or np.any(regions < 0):
        raise ValueError('require one nonnegative integer region per triangle')
    return ImportedMesh(mesh, regions.astype(np.int64), mesh_quality(mesh), source_sha256)


def load_mesh(path, *, orient=False):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() == '.msh':
        payload = _gmsh22(data.decode('utf-8'))
    else:
        payload = json.loads(data)
    try:
        return validate_payload(payload, orient=orient, source_sha256=hashlib.sha256(data).hexdigest())
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('invalid external mesh structure') from exc


def save_mesh(path, imported):
    mesh = imported.mesh
    payload = dict(schema_version=1, artifact='triangular_mesh', nodes=mesh.nodes.tolist(),
                   triangles=mesh.triangles.tolist(), boundary_edges=mesh.boundary_edges.tolist(),
                   boundary_tags=mesh.boundary_edge_tags.tolist(), material_regions=imported.material_regions.tolist())
    with Path(path).open('x') as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False)+'\n')


def _gmsh22(text):
    sections, current = {}, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('$End'):
            if current is None or line != '$End'+current:
                raise ValueError('mismatched Gmsh section')
            current = None
        elif line.startswith('$'):
            current = line[1:]
            if current in sections:
                raise ValueError('duplicate Gmsh section')
            sections[current] = []
        elif current:
            sections[current].append(line)
        else:
            raise ValueError('data outside Gmsh section')
    if current is not None or sections.get('MeshFormat') != ['2.2 0 8']:
        raise ValueError('only ASCII Gmsh 2.2 with 8-byte floats is supported')
    if set(sections)-{'MeshFormat', 'PhysicalNames', 'Nodes', 'Elements'}:
        raise ValueError('unsupported Gmsh sections; export a static mesh')
    def records(name):
        rows = sections.get(name, [])
        if not rows or int(rows[0]) != len(rows)-1:
            raise ValueError(f'invalid Gmsh {name} count')
        return rows[1:]
    names = {}
    if 'PhysicalNames' in sections:
        for row in records('PhysicalNames'):
            tokens = shlex.split(row)
            if len(tokens) != 3:
                raise ValueError('invalid physical name')
            key = int(tokens[0]), int(tokens[1])
            if key in names:
                raise ValueError('duplicate physical name')
            names[key] = tokens[2]
    ids, nodes = {}, []
    for row in records('Nodes'):
        tokens = row.split()
        if len(tokens) != 4:
            raise ValueError('invalid node record')
        identifier = int(tokens[0]); x, y, z = map(float, tokens[1:])
        if identifier <= 0 or identifier in ids or z != 0:
            raise ValueError('nodes need distinct positive IDs and z=0')
        ids[identifier] = len(nodes); nodes.append([x, y])
    triangles, edges, tags, regions, element_ids = [], [], [], [], set()
    for row in records('Elements'):
        tokens = list(map(int, row.split()))
        if len(tokens) < 3:
            raise ValueError('invalid element record')
        identifier, kind, count = tokens[:3]
        if identifier <= 0 or identifier in element_ids or count < 0:
            raise ValueError('invalid element ID/tags')
        element_ids.add(identifier)
        if kind not in (1, 2, 15):
            raise ValueError('only linear line, triangle and point elements are supported')
        expected = {1: 2, 2: 3, 15: 1}[kind]
        if len(tokens) != 3+count+expected:
            raise ValueError('invalid element arity')
        try:
            connectivity = [ids[i] for i in tokens[3+count:]]
        except KeyError as exc:
            raise ValueError('unknown node ID') from exc
        physical = tokens[3] if count else 0
        if kind == 1:
            if physical <= 0:
                raise ValueError('every boundary line requires a physical tag')
            edges.append(connectivity); tags.append(names.get((1, physical), str(physical)))
        elif kind == 2:
            triangles.append(connectivity); regions.append(physical)
    return dict(schema_version=1, artifact='triangular_mesh', nodes=nodes, triangles=triangles,
                boundary_edges=edges, boundary_tags=tags, material_regions=regions)
