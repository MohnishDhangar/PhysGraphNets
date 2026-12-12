"""Record where an attempt was launched independently from the sealed solver identity."""
from pathlib import Path
import subprocess
from .records import digest,read


def revision():
    root = Path(__file__).resolve().parents[3]
    if (root/'.git').exists():
        git = ['git','-C',str(root)]
        head = subprocess.check_output([*git,'rev-parse','HEAD'],text=True).strip()
        dirty = subprocess.check_output([*git,'status','--porcelain','--','src/physgraph','configs/teacher'])
        return dict(checkout=head,modified=bool(dirty))
    if (root/'build.json').is_file():
        return read(root/'build.json')
    return dict(checkout=None,modified=None)


def launcher():
    return dict(**revision(),source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
