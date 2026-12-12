"""Score-free loss-of-seal rehearsal on read-only views of real H1 jobs."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .recovery import chain, execute
from .trajectory import configuration, resolve
from .records import digest, publish, read, require


def rehearse(work, spec, out):
    evidence = {}
    for job in ('F32-H1','R32-H1'):
        d = resolve(job,work/job/'mesh.msh',spec)
        config = configuration(d,job)
        pilot = work/'pilot'/job
        full = work/'full'/job
        with TemporaryDirectory(dir=work) as tmp:
            prefix = Path(tmp)/'original_blocks'
            suffix = Path(tmp)/'finalization'
            prefix.mkdir()
            suffix.mkdir()
            for p in full.iterdir():
                if p.name == 'resolved.json' or p.name.startswith(('attempt-', 'segment-')):
                    (prefix/p.name).symlink_to(p.resolve())
            interrupted = suffix/'complete.json.pending'
            interrupted.write_bytes(b'{"status":"COM')
            checks = {}
            def reject(label, inputs, expected):
                try:
                    chain(d,config,inputs,complete=True)
                except ValueError as exc:
                    require(expected in str(exc),str(exc))
                    checks[label] = 'REJECTED'
                else:
                    raise AssertionError(label)
            reject('missing completion',[pilot,prefix],'missing completion')
            receipt = execute(d,job,suffix,prior=[pilot,prefix])
            require(receipt==read(full/'complete.json') and
                    digest(full/'complete.json')==digest(suffix/'complete.json'),'seal changed')
            require(not any(suffix.glob('segment-*')),'unexpected field writes')
            reject('duplicate seal',[pilot,full,suffix],'duplicate completion')
            wrong = Path(tmp)/'contradiction'
            wrong.mkdir()
            publish(wrong/'resolved.json',config)
            publish(wrong/'complete.json',dict(receipt,step=32))
            reject('conflicting seal',[pilot,full,wrong],'contradictory completion')
            evidence[job] = dict(checks=checks,tip=receipt['tip'],terminal_sha256=digest(suffix/'complete.json'),
                                 new_steps=read(suffix/'finalization.json')['new_steps'],
                                 preserved_pending=any(suffix.glob('.interrupted-*')))
            print(job,checks,flush=True)
        del d
    publish(out/'recovery_rehearsal.json',evidence)
