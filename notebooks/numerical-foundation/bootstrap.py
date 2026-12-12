"""Standard-library notebook bootstrap. Verify every dependency before import."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
import zipfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1048576),b''):
            h.update(data)
    return h.hexdigest()


def checked_name(key):
    if not key or Path(key).is_absolute() or '..' in Path(key).parts or '\\' in key:
        raise ValueError('unsafe archive member '+key)
    return Path(key)


def materialize(source,target,marker,expected):
    if source.is_dir():
        manifest = (source/marker).read_bytes()
    else:
        with zipfile.ZipFile(source) as z:
            if len(z.namelist())!=len(set(z.namelist())):
                raise ValueError('duplicate members')
            manifest = z.read(marker)
    if expected and hashlib.sha256(manifest).hexdigest()!=expected:
        raise ValueError('wrong input version '+source.name)
    files = json.loads(manifest)['files']
    target.mkdir()
    for key,wanted in files.items():
        dst = target/checked_name(key)
        dst.parent.mkdir(exist_ok=True,parents=True)
        if source.is_dir():
            shutil.copyfile(source/key,dst)
        else:
            with zipfile.ZipFile(source) as z, z.open(key) as src, dst.open('xb') as out:
                shutil.copyfileobj(src,out)
        if sha(dst)!=wanted:
            raise ValueError('hash mismatch '+key)
    return target


def discover(input_root):
    found = {k:[] for k in ('study','runtime','result','full')}
    markers = dict(study='ab-study.json',runtime='micromamba',result='ab-result.json',
                   full='R32-layout/review/native-index.jsonl')
    for p in input_root.rglob('*'):
        if not p.is_file():
            continue
        if p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                names = set(z.namelist())
            for k,m in markers.items():
                if m in names:
                    found[k].append(p)
        else:
            for k,m in markers.items():
                if p.name==Path(m).name and p.as_posix().endswith('/'+m):
                    found[k].append(p.parents[len(Path(m).parts)-1])
    print('Attached inputs',found,flush=True)
    return found


def run_task(task,job,resume,seconds,until,inputs,working,study_sha):
    start = time.monotonic()
    if platform.machine()!='x86_64' or platform.system()!='Linux':
        raise RuntimeError('Linux x86-64 required')
    found = discover(inputs)
    for k in ['study','runtime']+(['full'] if task=='compare' else []):
        if len(found[k])!=1:
            raise ValueError('expected exactly one '+k+' input, found '+str(found[k]))
    if shutil.disk_usage(working).free<9_000_000_000:
        raise RuntimeError('less than 9 GB available for temporary environment and results')
    with tempfile.TemporaryDirectory(dir=working) as temp:
        scratch = Path(temp)
        study = materialize(found['study'][0],scratch/'study','ab-study.json',study_sha)
        runtime = found['runtime'][0]
        env = scratch/'env'
        base = scratch/'offline'
        base.mkdir()
        runtime_files = json.loads((study/'runtime.json').read_text())
        for key,h in runtime_files.items():
            dst = base/checked_name(key)
            dst.parent.mkdir(exist_ok=True,parents=True)
            if runtime.is_dir():
                shutil.copyfile(runtime/key,dst)
            else:
                with zipfile.ZipFile(runtime) as z, z.open(key) as src, dst.open('xb') as out:
                    shutil.copyfileobj(src,out)
            if sha(dst)!=h:
                raise ValueError('invalid runtime '+key)
        opts = dict(os.environ,PYTHONPATH=str(study/'src'),PYTHONNOUSERSITE='1',
                    HOME=str(scratch),MPLBACKEND='Agg',UCX_TLS='self',MPLCONFIGDIR=str(scratch/'mpl'))
        for name in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):
            opts[name+'_NUM_THREADS']='1'
        import runpy
        runpy.run_path(str(study/'src/physgraph/foundation/offline.py'))['install'](base,env)
        opts['PATH']=str(env/'bin')+os.pathsep+opts['PATH']
        stamp = time.strftime('%Y%m%d-%H%M%S',time.gmtime())
        stem = f'{task}-{job}-{stamp}'
        result = working/(stem+'.zip')
        cmd = [str(env/'bin/python'),'-u','-m','physgraph.foundation.jobs',task,'--job',job,
               '--work',str(scratch/'work'),'--export',str(result),'--until',str(until),
               '--reserve-gb','2']
        if resume:
            cmd.append('--resume')
        for i,source in enumerate(found['result']):
            folder = materialize(source,scratch/f'prior-{i}','ab-result.json',None)
            if (folder/'resolved.json').is_file():
                cmd += ['--prior',str(folder)]
        if task=='compare':
            cmd += ['--archive',str(found['full'][0])]
        cmd += ['--seconds',str(int(seconds-(time.monotonic()-start)))]
        print('Launching',cmd,flush=True)
        with (working/(stem+'.log')).open('x') as log:
            with subprocess.Popen(cmd,cwd=study,env=opts,text=True,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise RuntimeError('worker failed, inspect log and verify any partial prefix')
        print(result,sha(result))
