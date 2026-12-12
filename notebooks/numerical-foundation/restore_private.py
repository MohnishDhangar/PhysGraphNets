"""Recover the original H1 prefixes, suffixes and matching monitor records offline."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from bootstrap import materialize, sha

STUDY = Path(__file__).resolve().parents[2]/'docs/numerical-foundation-phase-a-b'


def restore(work):
    inputs = work/'private-exports'
    records = json.loads((STUDY/'process_receipts.json').read_bytes())
    sizes = json.loads((STUDY/'storage.json').read_bytes())['jobs']
    versions = {}
    receipts = {}
    scratch = 0
    for job in ('F32-H1','R32-H1'):
        config = json.loads((STUDY/(job+'-resolved.json')).read_bytes())
        if sha(work/job/'mesh.msh') != config['mesh_sha256']:
            raise ValueError('wrong prepared mesh '+job)
        receipts.update(records[job]['receipts'])
        for stage in ('pilot','full'):
            original = inputs/f'{job}-{stage}.zip'
            meta = sizes[job]['archive'][stage]
            if sha(original)!=meta['sha256'] or meta['sha256']!=records[job]['versions'][stage]:
                raise ValueError('wrong private input '+original.name)
            versions[Path(stage)/job] = original
            scratch += meta['expanded_bytes']
    if shutil.disk_usage(work).free < 25_000_000_000 + scratch + 100_000_000:
        raise ValueError('need 25 GB reserve above extracted versions and staging')
    targets = [*versions,*map(Path,receipts)]
    for name in targets:
        if (work/name).exists() or (work/name).is_symlink():
            raise FileExistsError('existing data '+str(name))
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        for target, original in versions.items():
            (root/target).parent.mkdir(exist_ok=True)
            materialize(original,root/target,'ab-result.json',None)
        for name,receipt in receipts.items():
            (root/name).write_text(json.dumps(receipt))
        for target in targets:
            (work/target).parent.mkdir(exist_ok=True,parents=True)
            (root/target).rename(work/target)
    print('Restored four archive versions and',len(receipts),'monitor records. Run foundation verify.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',default=Path('outputs'),type=Path)
    restore(parser.parse_args().work)
