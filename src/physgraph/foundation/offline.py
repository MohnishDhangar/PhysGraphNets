"""Build or install an offline Linux environment from the exact explicit lock."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import zipfile


def sha(path,algorithm='sha256'):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,algorithm).hexdigest()


def packages(lock):
    for line in lock.read_text().splitlines():
        if line.startswith('https://'):
            name,md5 = line.split('/')[-1].split('#')
            yield name,md5


def bundle(dest,cache,lock):
    files = {p.name:p for ext in ('*.conda','*.tar.bz2') for p in cache.rglob(ext)}
    with zipfile.ZipFile(dest.with_suffix('.tmp'),'x') as z:
        z.write(shutil.which('micromamba'),'micromamba')
        z.write(lock,'lock.txt')
        for name,md5 in packages(lock):
            if sha(files[name],'md5')!=md5:
                raise ValueError('package mismatch '+name)
            z.write(files[name],'pkgs/'+name)
    dest.with_suffix('.tmp').rename(dest)
    print(sha(dest),flush=True)


def install(folder,prefix):
    tool = folder/'micromamba'
    tool.chmod(0o755)
    lines = ['@EXPLICIT']
    for name,md5 in packages(folder/'lock.txt'):
        path = folder/'pkgs'/name
        if sha(path,'md5')!=md5:
            raise ValueError(name)
        lines.append(path.resolve().as_uri()+'#'+md5)
    spec = folder/'local.txt'
    spec.write_text('\n'.join(lines)+'\n')
    subprocess.run([str(tool),'create','--no-rc','--offline','-y','-p',str(prefix),'-f',str(spec)],
                   check=True,env=dict(os.environ,HOME=str(folder.resolve()),MAMBA_ROOT_PREFIX=str(folder.resolve()/'cache'),
                                       MAMBA_EXTRACT_THREADS='1'))
