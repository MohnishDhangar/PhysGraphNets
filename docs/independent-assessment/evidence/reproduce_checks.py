"""Replay the assessment's bounded algebra/retained-field checks; no CFD advance."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', required=True, type=Path)
parser.add_argument('--stage3a', required=True, type=Path)
parser.add_argument('--reference', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
SOURCE = '4ec8028fd3fad3883db24a9d2c2b954085a6dc57'
ARCHIVE = '5d7e63764bf4874fca839be160b62203b9cd56d483fbbb37587709033979b991'
REFERENCE = '18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, data):
    (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


revision = subprocess.check_output(['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True).strip()
if revision != SOURCE or sha(args.stage3a) != ARCHIVE or sha(args.reference) != REFERENCE:
    raise ValueError('Source or input identity differs from this audit')
if subprocess.check_output(['git', '-C', str(args.source), 'status', '--porcelain', '--untracked-files=no'], text=True):
    raise ValueError('Tracked source changes: use the unchanged audit checkout')
args.output.mkdir(parents=True, exist_ok=False)
selected = ['raw/l32-5ms-native25-88/request/fields_history.npz',
            'raw/l32-2p5ms-native25-88/request/fields_history.npz',
            'raw/ng-516-524-exact/request/prefix_witness.npz']
with zipfile.ZipFile(args.stage3a) as archive:
    for line in archive.read('SHA256SUMS').decode().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*').removeprefix('./')
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError(f'Archive member mismatch: {name}')
    selected += [n for n in archive.namelist() if n.startswith('fixtures/') and n.endswith('.npz')]
    for name in selected:
        path = args.output / 'inputs' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name))

sys.path.insert(0, str(args.source.resolve() / 'src'))
import numpy as np
import scipy
from scipy.sparse import load_npz
from physgraph.experiments.stage1_dfg import geometry
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.fem.iterative_velocity_projection import IterativePrescribedTraceProjection
from physgraph.experiments.stage1_evidence import score_saved_fields

result = {'scope': 'algebra only, no new CFD trajectories', 'fixtures': [], 'projection': []}
for folder in sorted((args.output / 'inputs/fixtures').glob('step*')):
    a = load_npz(folder / 'matrix.npz')
    with np.load(folder / 'vectors.npz', allow_pickle=False) as data:
        b, x = data['rhs'], data['reference']
        r = a @ x - b
        n = a.shape[0] - 7651
        result['fixtures'].append(dict(case=folder.name, shape=list(a.shape),
            rhs_norm=float(np.linalg.norm(b)), residual_norm=float(np.linalg.norm(r)),
            relative_rhs_residual=float(np.linalg.norm(r) / np.linalg.norm(b)),
            scaled_max1_residual=float(np.linalg.norm(r) / max(1, np.linalg.norm(b))),
            nonsymmetry=float(np.linalg.norm((a-a.T).data) / np.linalg.norm(a.data)),
            pressure_block_max=float(np.max(np.abs(a[n:, n:].data), initial=0)),
            stored_vector_keys=data.files))

grid = geometry(dict(level=2, dt=.005, start=0, last=1))
check = ScreenChecks(grid.space, grid.case)
fixed = np.unique(np.concatenate(list(check.fixed.values())))
direct = PrescribedTraceVelocityProjection(check.ops, fixed)
iterative = IterativePrescribedTraceProjection(check.ops, fixed)
u = np.zeros((len(grid.space.points), 2))
for tag, ids in check.fixed.items():
    u[ids] = grid.case.boundary_velocity[tag](grid.space.points[ids], .02)
u = direct.project(u)
v = np.random.default_rng(615).normal(size=u.shape)
v[fixed] = 0
for eps in (0., 1e-16, 1e-12, 1e-8, 1e-4):
    value = u + eps*v
    rhs = float(np.linalg.norm(check.ops.divergence @ value.T.ravel()))
    reference = direct.project(value)
    row = dict(perturbation=eps, rhs_norm=rhs,
               direct_change_max=float(np.max(np.abs(reference-value))))
    try:
        actual = iterative.project(value)
        row.update(status='passed', max_direct_difference=float(np.max(np.abs(actual-reference))))
    except RuntimeError as error:
        row.update(status='rejected', reason=str(error))
    row.update(normalized_residual=iterative.true_residual,
               original_residual=rhs*iterative.true_residual, iterations=iterative.iterations)
    result['projection'].append(row)
save('diagnostic-results.json', result)

score = score_saved_fields(args.output / 'inputs/raw/ng-516-524-exact/request/prefix_witness.npz', args.reference)
save('ng-independent-rescore.json', score)

started = time.perf_counter()
grid = geometry(dict(level=32, dt=.005, start=0, last=1))
check = ScreenChecks(grid.space, grid.case)
rows = []
for name in ('l32-5ms-native25-88', 'l32-2p5ms-native25-88'):
    with np.load(args.output / 'inputs/raw' / name / 'request/fields_history.npz', allow_pickle=False) as data:
        div = check.ops.divergence @ data['velocity'].T.ravel()
        rows.append(dict(case=name, step=int(data['step']), dt=float(data['dt']),
            rhs_norm=float(np.linalg.norm(div)),
            weak_divergence=float(np.sqrt(np.sum(div**2/check.ops.pressure_integrals)))))
save('l32-divergence-audit.json', dict(scope='Retained step88 fields; no advance or projection solve',
    results=rows, wall_s=time.perf_counter()-started,
    peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
save('replay-environment.json', dict(source=revision, python=sys.version,
    numpy=np.__version__, scipy=scipy.__version__, stage3a_sha256=ARCHIVE, reference_sha256=REFERENCE))
print(json.dumps(dict(status='completed', output=str(args.output), ng_score=score['results']), indent=2))
