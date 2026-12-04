"""Stage 3B campaign entry point, shared by local verification and notebooks."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from . import resources
from .scoring import REFERENCES
from .seals import complete, digest, publish, read, record, safe_file, verify

SOURCE=Path(__file__).resolve().parents[4]
MODULE='physgraph.experiments.stage3b.worker'
MIB=2**20


class Campaign:
    def __init__(self, config):
        self.config=config
        self.root=Path(config['output']).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.venue=config['venue']
        if self.venue not in ('local','kaggle'):
            raise ValueError('venue must be local or kaggle')
        self.bundle=Path(config['package']).resolve()
        self.stage2=Path(config['stage2']).resolve()
        self.stage3a=Path(config['stage3a']).resolve()
        self.seed_index=read(self.bundle/'inputs/seeds.json')
        self.install=read(Path(config['environment_receipt'])) if config.get('environment_receipt') else {}
        self.env={'PYTHONPATH':str(SOURCE/'src'), 'XDG_CACHE_HOME':str(Path(config.get('cache','/tmp/physgraph-stage3b-cache')))}
        self.py=Path(config.get('fenics_python',sys.executable)).absolute()
        self.ng=Path(config['ng_python']).absolute()
        self.deadline=float(config['deadline_epoch'])
        self.output_limit=int(config['output_limit_bytes'])
        self.export=int(config.get('export_margin_s',2700 if self.venue=='kaggle' else 15))
        self.reserve=int(config.get('reserve_bytes',3*resources.GIB if self.venue=='kaggle' else resources.GIB))
        if self.venue=='kaggle':
            if not self.root.is_relative_to(Path('/kaggle/working')) or not self.stage3a.exists():
                raise ValueError('Kaggle mode requires working/output and verified inputs')
            if self.output_limit>14_000_000_000 or self.export<2700 or self.reserve<3*resources.GIB:
                raise ValueError('Kaggle output, export or reserve setting violates campaign envelope')
        self.cpus=resources.inspect(self.root,deadline=self.deadline,output_limit=self.output_limit)['physical_cpus']

    def receipt(self, action, family, config, attempt, *, cap, wall, size, cores=1):
        python=self.ng if family=='ng' and action in ('solve','versions') else self.py
        values=dict(ram=cap*MIB,wall=wall,bytes=size,reserve=self.reserve,deadline=self.deadline,
                    export=self.export,output=self.output_limit)
        argv=[python,'-m',MODULE,action,config,attempt]
        return resources.run([(self.cpus[:cores],argv,self.env|{'PATH':str(python.parent)+':'+os.environ['PATH']})],attempt/action,self.root,values)

    def gate(self):
        if not self.config.get('gate'):
            raise ValueError('attach the verified notebook 00 persistence receipt')
        path=Path(self.config['gate']).resolve()
        proof=read(path)
        persistence=safe_file(path.parent,proof['persistence_file'])
        if (proof['status']!='pass' or proof['venue']!=self.venue or proof['versions']!=self.versions()
                or proof['source_commit']!=self.revision() or proof['persistence_sha256']!=digest(persistence)):
            raise ValueError('persistence/environment gate does not match the active allocation')

    def revision(self):
        return subprocess.check_output(['git','-C',SOURCE,'rev-parse','HEAD'],text=True).strip()

    def versions(self):
        out={}
        for family,python in [('dfg',self.py),('ng',self.ng)]:
            env=os.environ|self.env|dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',UCX_TLS='self')
            out[family]=json.loads(subprocess.check_output([python,'-m',MODULE,'versions',family],
                                                          env=env,text=True,timeout=50).splitlines()[-1])
        return out

    def job(self, entry):
        job=dict(entry)
        family=job['family']
        job.update(venue=self.venue,meshes=str(self.stage2/'results/runs/graded-naca'),
                   ng_source=str(Path(self.config['ng_source']).resolve()))
        settings=job['settings']
        job.setdefault('checkpoint_every',4 if family=='ng' else 32)
        job.setdefault('start',0)
        if family=='airfoil':
            job.setdefault('horizon',40.)
        if job.get('seed_id'):
            seed=self.seed_index[job['seed_id']]
            job.update(seed=seed,history=str(safe_file(self.stage3a,seed['member'])),start=seed['step'])
        if job.get('parent_segment'):
            prior=Path(job['parent_segment']).resolve()
            manifest=verify(prior)
            job.update(start=manifest['accepted'][1],history=str(safe_file(prior,manifest['checkpoint'])))
        if job.get('history'):
            job['history']=str(Path(job['history']).resolve())
        if job.get('reference_level'):
            level=job['reference_level']
            if str(level) not in self.config['references']:
                raise ValueError(f'frozen level-{level} reference was not attached')
            job.update(reference=str(Path(self.config['references'][str(level)]).resolve()),
                       reference_sha256=REFERENCES[level])
        if family=='ng' and (settings!=dict(level=16,dt=.005,arm='full_newton') or job.get('reference_level')!=16):
            raise ValueError('NGSolve campaign requires the one-thread original 5 ms control and L16 scoring')
        if not 0<=job['start']<job['last'] or job['checkpoint_every']<1:
            raise ValueError('invalid segment range')
        return job

    def execute(self, entry, *, calibration=False):
        job=self.job(entry)
        family=job['family']
        start,last=job['start'],job['last']
        steps=last-start
        caps={'dfg':(1550,3000,1100),'airfoil':(900,0,700),'ng':(950,0,800)}
        if calibration and self.venue=='local' and job['settings'].get('level')==2:
            caps['dfg']=(650,700,650)
        cap,post,scorer=caps[family]
        data_mib={'dfg':5,'airfoil':2,'ng':2}[family]*steps+48+8*(steps//job['checkpoint_every'])
        prior=None
        if entry.get('calibration_segment'):
            prior=verify(Path(entry['calibration_segment']))
            if prior['calibration']['venue']!=self.venue or prior['contract']['family']!=family:
                raise ValueError('calibration venue or solver mismatch')
            if prior['contract']['configuration']!=job['settings']:
                raise ValueError('calibrate the selected physical/numerical arm first')
            measured=prior['calibration']
            length=prior['accepted'][1]-prior['accepted'][0]+1
            measured_rate=max(measured['wall_s']/length,measured.get('seconds_per_step_upper',0))
            job['previous_seconds_per_step']=measured_rate
            bound=max(20.,1.5*steps*measured_rate+1.5*(measured['score_s']+measured.get('seal_s',0))+10)
        else:
            if steps> (16 if family=='ng' else 32):
                raise ValueError('attach a measured completed segment before expanding the job')
            bound={'dfg':65+4*steps,'ng':40+12*steps,'airfoil':30+4*steps}[family]
        if entry.get('wall_s') is not None:
            if entry['wall_s'] < bound and not calibration:
                raise ValueError('declared wall cap is below the measured admission estimate')
            bound=entry['wall_s']
        job['wall']=bound
        if time.time()+bound+self.export>=self.deadline:
            raise ValueError('measured request budget exceeds remaining time')
        attempt=self.root/f"{family}-{start+1:06d}-{last:06d}-{uuid4().hex[:8]}"
        attempt.mkdir()
        path=attempt/'job.json'
        publish(path,job)
        publish(attempt/'admission.json',dict(estimated_wall_s=bound, estimated_bytes=data_mib*MIB,
                                             prior_complete=entry.get('calibration_segment')))
        admitted=resources.inspect(self.root,deadline=self.deadline,output_limit=self.output_limit)
        if min(self.output_limit-resources.tree_bytes(self.root),admitted['scratch_free_bytes']-resources.GIB)<data_mib*MIB:
            publish(attempt/'failure.json',dict(phase='admission',status='refused',reason='predicted output'))
            return attempt
        phase_caps=[('solve',cap),('post',post),('finalize',scorer)]
        available_until=time.time()+bound
        for phase,mem in phase_caps:
            if not mem or phase=='post' and job.get('integrated'):
                continue
            remaining=min(available_until,self.deadline-self.export)-time.time()
            if remaining<=1:
                publish(attempt/'failure.json',dict(phase=phase,status='refused',reason='segment deadline'))
                return attempt
            receipt=self.receipt(phase,family,path,attempt,cap=mem,wall=remaining,size=data_mib*MIB)
            if receipt['status']!='complete':
                publish(attempt/'failure.json',dict(phase=phase,status=receipt['status'],reason=receipt['reason']))
                return attempt
        self.finish(attempt)
        return attempt

    def finish(self, attempt):
        ready=read(attempt/'ready.json')
        complete(attempt, read(attempt/'run_contract.json'),read(attempt/'parent.json'),
                 ready['first'],ready['last'],safe_file(attempt,ready['checkpoint']),
                 ready['spools'],ready['calibration'])

    def persistence(self, mode):
        persistence=self.root/'persistence'
        persistence.mkdir()
        job=dict(family='dfg',settings=dict(level=2,dt=.00125,arm='N1'),last=4,checkpoint_every=2)
        versions=self.versions()
        if mode=='prepare':
            control=self.execute(job,calibration=True)
            interrupted=self.execute(job|dict(interrupt_at=2),calibration=True)
            before=self.execute(job|dict(interrupt_at=1),calibration=True)
            verify(control)
            for attempt,step in ((interrupted,2),(before,1)):
                exits=read(attempt/'solve/receipt.json')['exits']
                if (attempt/'COMPLETE.json').exists() or exits!=[75]:
                    raise ValueError('deliberately stopped attempt was not rejected')
                if (attempt/'request/checkpoint_000002.seal.json').exists()!=(step==2):
                    raise ValueError('checkpoint publish boundary was not respected')
            paths={'control':control,'interrupted':interrupted,'before':before}
            names={key:path.name for key,path in paths.items()}
            files={p.relative_to(self.root).as_posix():record(p)
                   for a in paths.values() for p in a.rglob('*') if p.is_file()}
            pointer=dict(venue=self.venue, attempts=names,files=files, versions=versions,
                         status='save_and_reattach_required',source_commit=self.revision(),
                         session_id=self.config.get('session_id'))
            publish(persistence/'PERSISTENCE_EXPORT.json',pointer)
            return persistence
        attached=Path(self.config['persistence_input']).resolve()
        pointer=read(attached/'persistence/PERSISTENCE_EXPORT.json')
        if pointer['venue']!=self.venue or versions!=pointer['versions'] or pointer['source_commit']!=self.revision():
            raise ValueError('different persistence replay environment')
        for name,expected in pointer['files'].items():
            if record(safe_file(attached,name))!=expected:
                raise ValueError(f'changed saved notebook artifact {name}')
        if self.venue=='kaggle' and (not attached.is_relative_to(Path('/kaggle/input'))
                or not self.config.get('session_id') or pointer['session_id']==self.config['session_id']):
            raise ValueError('restore requires a saved input mounted in a fresh notebook session')
        control=attached/pointer['attempts']['control']
        interrupted=attached/pointer['attempts']['interrupted']
        verify(control)
        resumed=self.execute(job|dict(start=2,history=str(interrupted/'request/checkpoint_000002.npz')),calibration=True)
        verify(resumed)
        errors={}
        for field in ('velocity','pressure'):
            head=np.fromfile(control/f'request/native/{field}.raw',dtype=np.float64).reshape(4,-1)[2:]
            tail=np.fromfile(resumed/f'request/native/{field}.raw',dtype=np.float64).reshape(2,-1)
            errors[field]=float(np.max(np.abs(head-tail)))
        if max(errors.values())>1e-10:
            raise ValueError('overlap does not reproduce uninterrupted advancement')
        proof=dict(status='pass',venue=self.venue,error=errors,versions=versions,
                   input_export_sha256=digest(attached/'persistence/PERSISTENCE_EXPORT.json'),
                   resumed_complete_sha256=digest(resumed/'COMPLETE.json'))
        evidence=persistence/'PERSISTENCE_COMPARISON.json'
        publish(evidence,proof)
        publish(persistence/'ENVIRONMENT_GATE.json',proof|dict(source_commit=self.revision(),
            persistence_file=evidence.name,persistence_sha256=digest(evidence),
            resources=resources.inspect(self.root,deadline=self.deadline,output_limit=self.output_limit)))
        return persistence

    def chain(self, entry):
        family=entry['family']
        if family=='airfoil':
            self.airflow()
            if self.venue=='kaggle':
                proof=read(Path(self.config['airfoil_symmetry']))
                if proof['status']!='pass':
                    raise ValueError('attach the passed reflected zero-incidence control first')
                if entry['settings']['angle']==8:
                    zero=verify(Path(self.config['airfoil_zero_post_ramp']))
                    c=zero['contract']
                    if c['family']!='airfoil' or c['configuration']['angle']!=0 or zero['accepted'][1]*c['dt_ns']<=4*10**9:
                        raise ValueError('qualify a zero-incidence segment beyond the ramp first')
        planned=entry.get('target',entry['last'])
        steps=int(entry.get('steps_per_segment',16 if family=='ng' else 24))
        limit=int(entry.get('segments_per_session',1))
        previous=entry.get('parent_segment')
        completed=[]
        for _ in range(limit):
            job=self.job(entry)
            if job['last']>planned:
                raise ValueError('segment endpoint exceeds campaign target')
            path=self.execute(entry)
            print(path,flush=True)
            if not (path/'COMPLETE.json').is_file():
                raise SystemExit(2)
            completed.append(path)
            if job['last']==planned:
                break
            next_stop=min(planned,job['last']+steps)
            if family=='airfoil':
                milestones=[round(t/job['settings']['dt']) for t in (4,10,20,40)]
                next_stop=min([next_stop]+[i for i in milestones if job['last']<i<=next_stop])
            if time.time()+self.export+60>=self.deadline:
                break
            entry={k:v for k,v in entry.items() if k not in ('seed_id','history','start','wall_s')}
            entry |= dict(parent_segment=str(path),calibration_segment=str(path),last=next_stop)
        if completed:
            from .analysis import coverage
            paths=[Path(x) for x in self.config.get('ancestor_segments',[])]
            if previous and not paths:
                paths=[Path(previous)]
            prior=read(self.bundle/'inputs/coverage.json').get(family)
            summary=coverage(paths+completed,prior)
            summary['target_step']=planned
            summary['resume_from']=str(completed[-1].relative_to(self.root))
            publish(self.root/f'CHAIN-{uuid4().hex[:8]}.json',summary)

    def airflow(self):
        proof=self.root/'NACA_CONTROL.json'
        if proof.exists():
            return read(proof)['status']=='pass'
        from .airfoil import sign_control
        from physgraph.experiments.stage3a_airfoil import load_mesh
        report=sign_control(load_mesh(self.stage2/'results/runs/graded-naca',0))
        publish(proof,dict(status='pass',**report))
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','restore','segment','compare','throughput','coverage','symmetry'))
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    config=read(args.config)
    campaign=Campaign(config)
    with (campaign.root/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode in ('prepare','restore'):
            print(campaign.persistence(args.mode))
            return
        campaign.gate()
        if args.mode=='symmetry':
            from .analysis import symmetry
            campaign.airflow()
            common=dict(family='airfoil',last=8,checkpoint_every=4)
            settings=dict(angle=0,dt=.02,arm='Nstar')
            paths=[campaign.execute(common|dict(settings=s)) for s in (settings,settings|dict(reflected=True))]
            if any(not (path/'COMPLETE.json').is_file() for path in paths):
                raise SystemExit('symmetry worker incomplete; see the two retained attempt receipts')
            evidence=symmetry(*paths)
            publish(campaign.root/'NACA_SYMMETRY.json',evidence)
            if evidence['status']!='pass':
                raise SystemExit(2)
        elif args.mode=='segment':
            campaign.chain(config['job'])
        else:
            from .analysis import execute
            execute(campaign,args.mode)


if __name__=='__main__':
    main()
