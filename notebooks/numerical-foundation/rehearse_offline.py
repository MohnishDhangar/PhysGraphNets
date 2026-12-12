"""Local-only rehearsal of the three checked-in offline notebooks.

Use the matching study archive built from trusted source and the private H1
archives. This runs the actual notebook cells with local mount paths. There
are no solves. The loss fixture drops the last F seal and the last terminal
receipt from a temporary copy, and never edits an original archive.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from bootstrap import checked_name, sha

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]/'docs/numerical-foundation-phase-a-b'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expand(source, dest):
    dest.mkdir()
    with zipfile.ZipFile(source) as archive:
        names = set()
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = checked_name(entry.filename)
            check(name not in names, 'duplicate '+str(name))
            names.add(name)
            file = dest/name
            file.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(entry) as src, file.open('xb') as dst:
                shutil.copyfileobj(src,dst)


def before_completion(source,dest):
    """Produce an expanded fixture from original members except the last two records."""
    expand(source,dest)
    inventory = dest/'ab-result.json'
    meta = json.loads(inventory.read_text())
    final, = [p for p in dest.glob('attempt-*/end.json') if json.loads(p.read_text())['last']==6400]
    for path in (final,dest/'complete.json'):
        check(sha(path)==meta['files'].pop(path.relative_to(dest).as_posix()),'bad prior')
        path.unlink()  # only temporary fixture members just extracted above
    inventory.write_text(json.dumps(meta,sort_keys=True))


def launch(number, inputs, work, **options):
    path, = HERE.glob(number+'_*.ipynb')
    cells = json.loads(path.read_text())['cells']
    code = [''.join(c['source']) for c in cells if c['cell_type']=='code']
    check(len(code)==2,'expected configuration and bootstrap')
    ns = {}
    exec(compile(ast.parse(code[0]),str(path),'exec'),ns)
    ns.update(options)
    # Supply only the local equivalents of the two hosted mounts.
    text = code[1].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})')
    text = text.replace("Path('/kaggle/working')",f'Path({str(work)!r})')
    prior=set(work.glob('*.zip'))
    exec(compile(ast.parse(text),str(path),'exec'),ns)
    result, = set(work.glob('*.zip'))-prior
    return result


def compare(result):
    same = []
    counters = {}
    with zipfile.ZipFile(result) as z:
        for name in ['verified.json','convergence_summary.csv','numerical_eligibility.csv']:
            check(z.read(name)==(STUDY/name).read_bytes(),'mismatch '+name)
            same.append(name)
        for arm in ['layout','F','R','refined']:
            name = arm+'.json'
            local = json.loads((STUDY/name).read_bytes())
            offline = json.loads(z.read(name))
            counters[arm] = dict(local_peak_KiB=local.pop('peak_process_KiB'),
                                 offline_peak_KiB=offline.pop('peak_process_KiB'))
            check(local==offline, 'score mismatch '+name)
    return dict(byte_identical=same,equal_except_for_recorded_process_memory=counters)


def exercise(root, full, base):
    inputs,work = base/'input',base/'working'
    inputs.mkdir()
    work.mkdir()
    sizes = json.loads((STUDY/'storage.json').read_text())
    check(sha(full)==sizes['Full']['sha256'],'wrong Full archive')
    archive = root/'private-exports'
    for job in ['F32-H1','R32-H1']:
        for stage,meta in sizes['jobs'][job]['archive'].items():
            check(sha(archive/f'{job}-{stage}.zip')==meta['sha256'],'wrong private archive')
    # Exercise the expanded route on each type of input.
    study = root/'ab-study.zip'
    with zipfile.ZipFile(study) as z:
        pin = hashlib.sha256(z.read('ab-study.json')).hexdigest()
    for p in HERE.glob('*.ipynb'):
        check(pin in p.read_text(),'mismatched notebook and study bundle')
    expand(study,inputs/'study')
    expand(root/'ab-runtime.zip',inputs/'runtime')
    expand(archive/'F32-H1-pilot.zip',inputs/'pilot')
    result = launch('00',inputs,work,JOB='F32-H1')
    with zipfile.ZipFile(result) as z:
        validated = json.loads(z.read('validation.json'))
        check(validated['last_verified']==64 and not validated['sealed'],'wrong validation step')
    before_completion(archive/'F32-H1-full.zip',inputs/'suffix')
    result = launch('01',inputs,work,JOB='F32-H1',RESUME=True,STOP_AT=6400,SESSION_SECONDS=1200)
    with zipfile.ZipFile(result) as z,zipfile.ZipFile(archive/'F32-H1-full.zip') as original:
        check(z.read('complete.json')==original.read('complete.json'),'wrong repaired seal')
        check(not any(k.startswith('segment-') for k in z.namelist()),'repeated prefix')
        check(json.loads(z.read('finalization.json'))['new_steps']==0,'unexpected solve')
    (inputs/'finalization.zip').symlink_to(result)
    for stage in ('full','pilot'):
        (inputs/f'R-{stage}.zip').symlink_to(archive/f'R32-H1-{stage}.zip')
    expand(full,inputs/'full')
    result = launch('02',inputs,work)
    return dict(venue='local Linux with substituted mounts',hosted_kaggle='NOT_TESTED',
                notebooks={p.name:sha(p) for p in HERE.glob('*.ipynb')},
                study=sha(study),runtime=sha(root/'ab-runtime.zip'),manifest_pin=pin,
                validation_step=64,finalization_step=6400,new_steps=0,repaired_seal='byte-identical',
                compare=compare(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('outputs'))
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    check(not args.out.exists(),'refusing to replace a measurement')
    check(shutil.disk_usage(args.work).free>=32_000_000_000,'need 7 GB of scratch above 25 GB reserve')
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        report = exercise(args.work.resolve(),args.archive.resolve(),Path(tmp).resolve())
    with args.out.open('x') as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write('\n')
    print('Verified isolated notebook results and zero-step recovery.')


if __name__=='__main__':
    main()
