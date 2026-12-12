"""Reconcile the historical intake with the files actually executed."""
import hashlib
import subprocess
import zipfile
from pathlib import Path
from .records import ARCHIVE, digest, publish, require

REVISION = '4dac16471fbecb4dafebe60df36580b7ef7b5d85'
MAIN = '316252034f11812cc69bbef98fbe22e050cbd70e'
ROADMAP = '9837449e64960faef480147aaae8e70173d0295d'


def archive_record(path):
    with zipfile.ZipFile(path) as z:
        names = {f.filename for f in z.infolist() if not f.is_dir()}
        require(len(names)==sum(not f.is_dir() for f in z.infolist()),'repeated name')
        verified = set()
        if 'SHA256SUMS' in names:
            for line in z.read('SHA256SUMS').decode().splitlines():
                sha,name = line.split(maxsplit=1)
                name = name.removeprefix('*').removeprefix('./')
                with z.open(name) as f:
                    require(hashlib.file_digest(f,'sha256').hexdigest()==sha, name)
                verified.add(name)
        else:
            require(z.testzip() is None,'bad CRC')
        return dict(bytes=path.stat().st_size,sha256=digest(path),files=len(names),
                    verified_members=len(verified),unlisted=len(names-verified-{'SHA256SUMS'}))


def git(*args):
    return subprocess.check_output(['git',*args])


def intake(base,out):
    archives = [p for p in base.glob('PhysGraphNets*.zip') if 'Work_Handoff' not in p.name]
    for pattern in ['stage3a/*.zip','stage3b/*.zip','*Stage3*zip']:
        archives.extend((base/'outputs').glob(pattern))
    archives.extend([base/'Stage3_Closeout.zip',Path('outputs/stage2-evidence.zip')])
    records = {}
    for path in sorted(archives):
        print(path.name,flush=True)
        records[path.name]=archive_record(path)
    full, = [p for p in archives if records[p.name]['sha256']==ARCHIVE]
    root = 'R32-layout/source/'
    different = []
    component = {}
    with zipfile.ZipFile(full) as z:
        paths = git('ls-tree','-r','--name-only',REVISION,'src').decode().splitlines()
        for path in paths:
            if not path.endswith('.py'):
                continue
            snapshot = z.read(root+path)
            upstream = git('show',REVISION+':'+path)
            if upstream!=snapshot:
                different.append(path)
            if Path(path).is_file():
                component[path]=dict(git_sha256=hashlib.sha256(upstream).hexdigest(),
                    executed_sha256=hashlib.sha256(snapshot).hexdigest(),current_sha256=digest(Path(path)))
        require(different==['src/physgraph/teacher/trajectory.py'],'unexpected executable delta')
        preserved = [k for k,v in component.items() if v['executed_sha256']!=v['current_sha256']]
        require(all(git('show',MAIN+':'+k)==Path(k).read_bytes() for k in preserved),
                'unexpected change in non-teacher modules')
        for name in ('R32-layout/review/instrumentation.patch','R32-layout/tools/probe_analysis.py',
                     'F32-temporal/review/instrumentation.patch'):
            component[name]=dict(executed_sha256=hashlib.sha256(z.read(name)).hexdigest())
    publish(out/'source_manifest.json',dict(teacher_revision=REVISION,main=MAIN,roadmap=ROADMAP,
            delta=different,preserved_main=preserved,archives=records,compared_git_python=sum(k.endswith('.py') for k in paths),
            components=component))
