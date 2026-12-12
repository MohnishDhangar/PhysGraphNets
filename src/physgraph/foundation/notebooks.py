"""Generate pinned CPU notebook launchers without importing an IPython runtime."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path
from .transport import study

NAMES = ('00_validate_environment_and_inputs','01_refined_ellipse_trajectory_cpu',
         '02_refined_ellipse_spatial_comparison')
DOC = Path('notebooks/numerical-foundation')


def build(root):
    runtime = root/'ab-runtime.zip'
    with zipfile.ZipFile(runtime) as z:
        hashes = {}
        for key in z.namelist():
            with z.open(key) as stream:
                hashes[key]=hashlib.file_digest(stream,'sha256').hexdigest()
    (root/'runtime.json').write_text(json.dumps(hashes,sort_keys=True))
    path = root/'ab-study.zip'
    study(root,path)
    with zipfile.ZipFile(path) as z:
        pin = hashlib.sha256(z.read('ab-study.json')).hexdigest()
    for task,name in zip(('validate','run','compare'),NAMES,strict=True):
        intro = dict(validate='Check the CPU environment and selected mesh. Attaching previous versions also validates their continuity. Select only one layout. If last_verified is 6400 and sealed is false, use 01 with RESUME enabled and STOP_AT 6400 to finalize.',
           run='Advance exactly one chosen trajectory. Set RESUME to True only with a verified prefix. Attach every earlier disjoint output for that job. Each version returns only new steps. If all 6400 steps are present but the seal is missing, set STOP_AT 6400 and enable RESUME. Attach the returned seal-only ZIP with the original versions for scoring.',
           compare='Score both complete histories. Attach all versions for both layouts plus the original Full archive. Both jobs must end at 6,400. No time stepping.')[task]
        config = """# Change only this cell. SESSION_SECONDS means the remaining safe wall time.
JOB = 'F32-H1'  # F32-H1 or R32-H1, ignored for comparison
RESUME = False
SESSION_SECONDS = 3600
STOP_AT = 6400  # absolute multiple of 32
"""
        if task=='compare':
            config = "JOB = 'F32-H1'  # comparison uses both layouts\nRESUME = False\nSESSION_SECONDS = 3600\nSTOP_AT = 6400"
        content = [
            ('markdown',f'# Ellipse · {task} · CPU\n\n{intro}\n\nUse a private CPU notebook. Attach ab-study.zip and ab-runtime.zip from the same build, once each, zipped or expanded. Keep Internet off. Check the session limit and available space first. Run all cells using Save Version and Run All.'),
            ('code',config),
            ('markdown','## Verify the attachments and start the packaged worker\n\nLeave the next cell unchanged. Check the printed attachment list, selected mesh, resolved digest and starting step. A conflict stops the job. Reattach only the correct inputs to a clean version.'),
            ('code',(DOC/'bootstrap.py').read_text()+f"\nrun_task('{task}',JOB,RESUME,SESSION_SECONDS,STOP_AT,Path('/kaggle/input'),Path('/kaggle/working'),'{pin}')\n"),
            ('markdown','## Keep the private output\n\nDownload the printed ZIP and log after the saved version finishes. Compare its SHA-256 with the printed digest. VERSION_COMPLETE can be partial. For another trajectory version attach all earlier disjoint ZIPs and enable RESUME. COMPLETE requires 6,400 steps, 200 primary fields and 2,001 dense samples. Only the comparison checks the spatial screens.')]
        cells=[]
        for i,(kind,source) in enumerate(content):
            cell = dict(id=f'{task}-{i}',cell_type=kind,metadata={},source=source.splitlines(True))
            if kind=='code':
                ast.parse(source)
                cell.update(outputs=[],execution_count=None)
            cells.append(cell)
        nb = dict(nbformat=4,nbformat_minor=5,cells=cells,
                  metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
        (DOC/(name+'.ipynb')).write_text(json.dumps(nb,indent=1)+'\n')
