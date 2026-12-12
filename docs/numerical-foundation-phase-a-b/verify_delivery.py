"""Check published evidence without a CFD environment or private data.

Optional --history also reads the Git objects used to form the original
score manifest. Run from the study branch with a complete Git history.
"""
from argparse import ArgumentParser
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'src/physgraph'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE/name).read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def check_files(history):
    manifest = read('delivery_manifest.json')
    for name, expected in manifest['sha256'].items():
        need(fingerprint(ROOT/name) == expected, 'source or notebook changed '+name)
    old = read('experiment_manifest.json')
    for key, digest in old['score_sha256'].items():
        need(fingerprint(HERE/(key+'.json')) == digest, 'changed score '+key)
    if history:
        for name, expected in old['scorer'].items():
            blob = old['report_checkout']+':src/physgraph/foundation/'+name
            contents = subprocess.check_output(['git','show',blob], cwd=ROOT)
            need(sha256(contents).hexdigest() == expected, 'original scorer '+name)
    offline = read('notebook_validation.json')
    for name, digest in offline['notebooks'].items():
        path = ROOT/'notebooks/numerical-foundation'/name
        need(fingerprint(path) == digest, name)
        nb = json.loads(path.read_text())
        need(nb['nbformat']==4 and offline['manifest_pin'] in path.read_text(), 'study pin '+name)
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
    need(len(offline['notebooks'])==3, 'notebook coverage')


def check_runs():
    verified = read('verified.json')
    sources = read('experiment_manifest.json')['jobs']
    recovery = read('recovery_rehearsal.json')
    exports = read('field_export_audit.json')
    limits = read('qualification_protocol.json')['integrity']
    need(set(verified)==set(exports)==set(sources)=={'F32','R32','F32-H1','R32-H1'}, 'missing series')
    for name, run in verified.items():
        need((run['steps'],run['frames'],run['dense'])==(6400,200,2001), 'clock '+name)
        need(all(abs(run['maxima'][k])<=limit for k,limit in limits.items()), 'integrity '+name)
        audit = exports[name]
        need(audit['frames']==200 and audit['round_trip_max_abs']==0, 'export '+name)
        if name.endswith('-H1'):
            config = read(name+'-resolved.json')
            raw = json.dumps(config, sort_keys=True, separators=(',',':'), allow_nan=False).encode()
            need(run['run_id']==sources[name]['run_id']==sha256(raw).hexdigest(), 'configuration '+name)
            need(config['contract']['configuration']['dt']==0.00125, 'dt '+name)
            need(config['mesh_sha256']==sources[name]['mesh_sha256'], 'mesh '+name)
            for file, digest in config['source'].items():
                need(fingerprint(SOURCE/file)==digest, 'source '+file)
            receipt = recovery[name]
            need(run['tip']==sources[name]['tip']==receipt['tip'] and receipt['new_steps']==0,
                 'recovery '+name)
        else:
            need(run['effective_dt']==0.00125 and run['mesh_sha256']==sources[name]['mesh_sha256'],
                 'historical clock or mesh '+name)


def check_decisions():
    """Independently recover path-aware decisions from the four published score objects."""
    data = {k:read(k+'.json') for k in ('layout','F','R','refined')}
    limits = read('qualification_protocol.json')
    records = rows('convergence_summary.csv')
    decisions = {r['quantity']:r['status'] for r in rows('numerical_eligibility.csv')}
    quantities = {'drag','lift','moment','lift.timing'}
    quantities.update(region+'.'+field for region in ('bulk','wake','near_body')
                      for field in ('velocity','pressure'))
    labels = ['QUALIFIED_STRICT','QUALIFIED_LOOSE','FAILED']
    for q in sorted(quantities):
        event = q=='lift.timing'
        windows = ('primary','dense') if event else tuple(limits['windows'])
        thresholds = [1000*x for x in limits['native_event_s']] if event else limits['native_rms']
        outcomes = []
        for w in windows:
            row, = [r for r in records if r['quantity']==q and r['window']==w]
            for k, scores in data.items():
                if event:
                    need(scores[w]['matched'] and len(scores[w]['offset_ms'])==4, 'lift sequence '+k)
                    value = max(map(abs,scores[w]['offset_ms']))
                else:
                    value = scores['rms'][w][q]
                need(float(row[k])==value, 'unshifted value '+q+' '+k)
            error = max(float(row[k]) for k in ('F','R','refined'))
            rank = sum(error>x for x in thresholds)
            need(row['decision']==labels[rank], 'window decision '+q+' '+w)
            outcomes.append(rank)
        need(decisions[q]==labels[max(outcomes)], 'eligibility '+q)
    need(len(decisions)==14, 'eligibility coverage')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--history',action='store_true')
    args = parser.parse_args()
    check_files(args.history)
    check_runs()
    check_decisions()
    print('Verified source and notebook pins, clock and run records, and ten spatial decisions.')
