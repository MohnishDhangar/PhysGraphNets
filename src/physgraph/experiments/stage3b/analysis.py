"""Campaign-level coverage, controlled comparisons and throughput accounting."""
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from physgraph.evaluation.flow_wake_lift import phase_metrics

from . import resources
from .airfoil import stationarity
from .scoring import compare_sealed
from .seals import digest, publish, read, safe_file, verify


def coverage(paths, prior):
    ledger=[]
    preceding=None
    contract=None
    rows=[]
    airfoil=[]
    for root in paths:
        m=verify(root)
        if contract is not None and contract!=m['contract']:
            raise ValueError('coverage ledger mixes numerical contracts')
        contract=m['contract']
        if preceding:
            if m['accepted'][0]!=preceding['last']+1 or m['parent']['checkpoint_sha256']!=preceding['checkpoint_sha256']:
                raise ValueError('coverage has a discontinuity or incompatible ancestry')
        elif m['parent'] and m['parent']['step']!=m['accepted'][0]-1:
            raise ValueError('invalid initial ancestry')
        checkpoint=safe_file(root,m['checkpoint'])
        preceding=dict(first=m['accepted'][0],last=m['accepted'][1],
                       checkpoint_sha256=digest(checkpoint),complete_sha256=digest(root/'COMPLETE.json'))
        ledger.append(preceding)
        if (root/'score.json').exists():
            rows.extend(read(root/'score.json')['rows'])
        if contract['family']=='airfoil':
            import json
            airfoil.extend(json.loads(line) for line in (root/'request/steps.jsonl').read_text().splitlines())
    late=[x for x in rows if x['time_ns']>=6*10**9]
    events={}
    if len(late)>=3:
        for key,scale in [('lift',1.),('drag',1.),('pressure_difference',1.)]:
            events[key]=phase_metrics([r['time_ns']/10**9 for r in late],[r['reference'][key] for r in late],
                                      [r['candidate'][key] for r in late],scale)
    result=dict(contract=contract, preceding_witnesses=prior, segments=ledger,late_wake_unshifted=events,
                scored_time_count=len(rows),completed_to_step=ledger[-1]['last'] if ledger else None)
    if airfoil:
        result['airfoil_stationarity']=stationarity(airfoil)
        result['airfoil_milestones']={str(t):next((r for r in airfoil if abs(r['diagnostics']['time_s']-t)<1e-12),None)
                                     for t in (4,10,20,40)}
    return result


def benchmark(campaign):
    """Predeclared diagnostic L8 replicas, scored inside the timed process."""
    profile=campaign.config['benchmark']
    group=campaign.root/f"benchmark-{uuid4().hex[:8]}"
    group.mkdir()
    settings=dict(level=8,dt=.005,arm='N1')
    prior=verify(Path(profile['calibration_segment']))
    if (prior['contract']['configuration']!=settings or prior['calibration']['venue']!=campaign.venue):
        raise ValueError('benchmark needs a matched local venue calibration')
    from .campaign import MODULE,MIB
    measured=prior['calibration']
    steps=prior['accepted'][1]-prior['accepted'][0]+1
    budget=max(60,1.5*1600/steps*measured['wall_s']+2*measured['score_s']+30)
    profiles=((1,1),(1,2),(2,1))
    receipts=[]
    for repeat in range(profile.get('repeats',1)):
        for count,threads in profiles[repeat%3:]+profiles[:repeat%3]:
            tag=f'{repeat+1}-{count}x{threads}'
            work=group/tag
            work.mkdir()
            job=campaign.job(dict(family='dfg', settings=settings,last=1600,checkpoint_every=128,
                                  integrated=True,reference_level=8,wall=budget))
            options=work/'job.json'
            publish(options,job)
            paths=[work/f'case-{i}' for i in range(count)]
            jobs=[(campaign.cpus[i*threads:(i+1)*threads],
                   [campaign.py,'-m',MODULE,'complete-case',options,path],campaign.env)
                   for i,path in enumerate(paths)]
            if any(len(cpus)!=threads for cpus,_,_ in jobs):
                jobs=[([],argv,env) for _,argv,env in jobs]
            started=time.monotonic()
            limits=dict(ram=count*850*MIB,wall=budget,bytes=count*650*MIB,reserve=campaign.reserve,
                        deadline=campaign.deadline,export=campaign.export,output=campaign.output_limit)
            receipt=resources.run(jobs,work/'group',campaign.root,limits)
            accepted=0
            for path, code in zip(paths,receipt['exits']):
                if code==0 and (path/'ready.json').exists():
                    campaign.finish(path)
                    verify(path)
                    accepted+=1
            wall=time.monotonic()-started
            receipts.append(dict(tag=tag,status=receipt['status'],reason=receipt['reason'],
                accepted=accepted,attempted=count,wall_s=wall,cpu_hours=receipt['cpu_s']/3600,
                provisioned_cpu_hours=receipt['provisioned_cpu_s']/3600,
                aggregate_peak_bytes=receipt['peak_sampled_pss_or_rss_bytes'],
                scoring_inclusive_trajectories_per_hour=3600*accepted/wall,
                request_s=[read(p/'solve_time.json')['wall_s'] for p in paths if (p/'solve_time.json').exists()]))
            publish(work/'summary.json',receipts[-1])
    publish(group/'THROUGHPUT.json',dict(results=receipts,replicates=profile.get('repeats',1)))
    print(group)


def execute(campaign,mode):
    config=campaign.config
    if mode=='throughput':
        benchmark(campaign)
    elif mode=='compare':
        spec=config['comparison']
        output=campaign.root/f'compare-{uuid4().hex[:8]}'
        output.mkdir()
        options=output/'job.json'
        publish(options,dict(comparison=spec,meshes=str(campaign.stage2/'results/runs/graded-naca')))
        receipt=campaign.receipt('compare','dfg',options,output,cap=spec.get('ram_mib',3200),
                                  wall=spec.get('wall_s',400),size=128*2**20)
        if receipt['status']!='complete':
            raise SystemExit(2)
        print(output/'COMPARISON.json')
    else:
        paths=list(map(Path,config['segments']))
        family=verify(paths[0])['contract']['family']
        priors=read(campaign.bundle/'inputs/coverage.json')
        publish(campaign.root/'COVERAGE.json',coverage(paths,priors.get(family)))


def symmetry(original,reflection):
    """Check native reflection and load parity on chronologically matched 0° runs."""
    from .geometry import reflect_airfoil
    from .scoring import aligned, spool_frames
    from physgraph.experiments.stage3a_airfoil import load_mesh
    from physgraph.fem.stokes import taylor_hood_space
    from types import SimpleNamespace
    import json

    manifests=[verify(p) for p in (original,reflection)]
    specifications=[m['contract']['configuration'] for m in manifests]
    if (any(m['contract']['family']!='airfoil' for m in manifests)
            or specifications[0]!=dict(angle=0,dt=.02,arm='Nstar')
            or specifications[1]!=specifications[0]|{'reflected':True}
            or manifests[0]['accepted']!=manifests[1]['accepted']
            or not all(m['accepted'][0]==1 for m in manifests)):
        raise ValueError('require matched from-rest 0° original and reflected controls')
    # Reflection preserves the node and edge identities; solver canonical fields use the same ordering.
    job=read(original/'job.json')
    mesh=load_mesh(Path(job['meshes']),0)
    grid=(SimpleNamespace(mesh=m,space=taylor_hood_space(m),dt=.02) for m in (mesh,reflect_airfoil(mesh)))
    streams=[spool_frames(root,g,m['accepted'],'native')
             for root,g,m in zip((original,reflection),grid,manifests,strict=True)]
    err=dict(velocity=0.,pressure=0.,lift=0.,drag=0.,moment=0.)
    for (_,u,p),(_,v,q) in aligned(*map(iter,streams)):
        err['velocity']=max(err['velocity'],float(np.max(np.abs(u*[1,-1]-v))))
        err['pressure']=max(err['pressure'],float(np.max(np.abs(p-q))))
    rows=[list(map(json.loads,(p/'request/steps.jsonl').read_text().splitlines())) for p in (original,reflection)]
    for a,b in zip(*rows,strict=True):
        for k,sign in [('lift',-1),('drag',1),('moment',-1)]:
            err[k]=max(err[k],abs(a['load'][k]-sign*b['load'][k]))
    return dict(status='pass' if max(err.values())<=1e-8 else 'failed',max_absolute_error=err,
                source_segments=[digest(p/'COMPLETE.json') for p in (original,reflection)],
                accepted=manifests[0]['accepted'], acceptance=1e-8)


def airfoil_compare(left_root,right_root,intent,mesh_dir):
    """Unshifted native FE and signed load comparison on common airfoil times."""
    import json
    from types import SimpleNamespace
    from physgraph.experiments.stage3a_airfoil import load_mesh
    from physgraph.fem.flow_transfer import field_mass
    from physgraph.fem.stokes import taylor_hood_space
    from .geometry import refine
    from .scoring import Overlay,aligned,spool_frames,clock_ns

    manifests=[verify(path) for path in (left_root,right_root)]
    a,b=[m['contract'] for m in manifests]
    if (a['family']!=b['family'] or a['family']!='airfoil' or a['physical']!=b['physical']
            or a['configuration'].get('reflected') or b['configuration'].get('reflected')):
        raise ValueError('airfoil convergence requires the same physical airfoil and incidence')
    matched_mesh=a['mesh_sha256']==b['mesh_sha256']
    if ((intent=='temporal' and (not matched_mesh or a['dt_ns']==b['dt_ns']))
            or (intent=='spatial' and (matched_mesh or a['dt_ns']!=b['dt_ns']))
            or (intent=='nonlinear' and (not matched_mesh or a['dt_ns']!=b['dt_ns']))):
        raise ValueError('uncontrolled airfoil comparison')
    grids=[]
    for manifest in manifests:
        c=manifest['contract']['configuration']
        mesh=load_mesh(mesh_dir,c['angle'])
        for _ in range(c.get('refinements',0)):
            mesh=refine(mesh)
        grids.append(SimpleNamespace(mesh=mesh,space=taylor_hood_space(mesh),dt=c['dt']))
    mass=[field_mass(grids[0].space,k) for k in (2,1)] if matched_mesh else None
    overlay=None if matched_mesh else Overlay(*(grid.space for grid in grids))
    if overlay and not overlay.same_domain:
        raise ValueError('airfoil fixed-domain spatial control changed the polygon')
    streams=[]
    loads=[]
    for path,m,g in zip((left_root,right_root),manifests,grids,strict=True):
        streams.append(spool_frames(path,g,m['accepted'],'native'))
        samples=[json.loads(line) for line in (path/'request/steps.jsonl').read_text().splitlines()]
        loads.append({r['step']*clock_ns(g.dt):r['load'] for r in samples})
    rows=[]
    for (stamp,u,p),(_,v,q) in aligned(*map(iter,streams)):
        fields=[]
        for k,(x,y) in enumerate(((u,v),(p,q))):
            e=overlay.energy(k,x,y)[0] if overlay else float(np.sum((x-y)*(mass[k]@(x-y))))
            fields.append(float(np.sqrt(e)))
        signed={k:loads[0][stamp][k]-loads[1][stamp][k] for k in ('lift','drag','moment')}
        rows.append(dict(time_ns=stamp,velocity_l2=fields[0],pressure_l2=fields[1],signed_difference=signed))
    if not rows:
        raise ValueError('no shared airfoil times')
    return dict(intent=intent,force_estimator='airfoil-symmetric-stress/v1',rows=rows,
                scientific_gate='open pending justified absolute coefficient floors')


def compare_worker(spec,mesh_dir):
    left,right=map(Path,(spec['candidate'],spec['reference']))
    a=verify(left)
    if a['contract']['family']=='airfoil':
        return airfoil_compare(left,right,spec['intent'],mesh_dir)
    return compare_sealed(left,right,spec['intent'],spec.get('kind','projected'))
