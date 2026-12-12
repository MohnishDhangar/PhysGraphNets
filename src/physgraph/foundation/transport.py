"""Portable checksummed transport. A notebook version is a disjoint delta."""
import json
import os
import tempfile
import zipfile
from pathlib import Path
from .records import digest, identity, require
from physgraph.experiments.stage3b.seals import sync_directory


def package(paths,dest,kind):
    paths = {str(k):v for k,v in paths.items()}
    manifest = dict(schema=1,kind=kind,files={k:digest(v) for k,v in paths.items()})
    temp = dest.with_suffix('.pending')
    require(not dest.exists(),'refusing to replace a finalized archive')
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name,path in sorted(paths.items()):
            z.write(path,name)
        z.writestr('ab-'+kind+'.json',json.dumps(manifest,sort_keys=True))
    with zipfile.ZipFile(temp) as z:
        require(z.testzip() is None,'archive corruption')
        import hashlib
        for key,sha in manifest['files'].items():
            with z.open(key) as stream:
                require(hashlib.file_digest(stream,'sha256').hexdigest()==sha,'changed during export')
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    os.link(temp,dest)
    temp.unlink()
    sync_directory(dest.parent)
    print('Published',dest.name,digest(dest),flush=True)
    return identity(manifest)


def result(root,dest):
    files = {p.relative_to(root):p for p in root.rglob('*') if p.is_file()
             and not any(part.startswith('.') or part.endswith('.pending') for part in p.relative_to(root).parts)}
    return package(files,dest,'result')


def study(meshes,dest):
    paths = {p:p for p in Path('src/physgraph').rglob('*.py')}
    for p in (Path('configs/teacher/ellipse-lift.json'),Path('configs/teacher/ellipse.json'),
              Path('configs/environments/fenicsx-linux-64.explicit.txt')):
        paths[p]=p
    for job in ('R32-H1','F32-H1'):
        paths[Path('inputs')/job/'mesh.msh'] = meshes/job/'mesh.msh'
    paths[Path('runtime.json')] = meshes/'runtime.json'
    from .build import revision
    with tempfile.TemporaryDirectory(dir=meshes) as tmp:
        build=Path(tmp)/'build.json'
        build.write_text(json.dumps(revision(),sort_keys=True))
        paths[Path('build.json')]=build
        return package(paths,dest,'study')
