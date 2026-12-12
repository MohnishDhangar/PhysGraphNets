"""Physical-time comparison matrix. No inference about unseen geometries."""
import csv
import tempfile
from pathlib import Path
import numpy as np

from physgraph.teacher.trajectory import wake_probe_map
from physgraph.teacher.traction_audit import TractionAudit
from .archive import extract
from .events import context, late_summary
from .mixed import pack, topology, unpack
from .records import DT, LIMITS, PROBES, identity, publish, read, require
from .scoring import Series, compare, historical, screen
from .regions import sensitivity
from .secondary import wall, wall_rms, window_fits
from .trajectory import configuration, state
from .selective import resolve
from .recovery import chain

PAIRS = dict(layout=('R32','F32'),F=('F32-H1','F32'),R=('R32-H1','R32'),
             refined=('R32-H1','F32-H1'))
OUTPUTS = ['bulk.velocity','wake.velocity','near_body.velocity','bulk.pressure',
           'wake.pressure','near_body.pressure','drag','lift','moment']


def trajectory(job,mesh,roots,spec):
    d = resolve(job,mesh,spec)
    config = configuration(d,job)
    paths,tip,samples,dense = chain(d,config,roots,complete=True)
    def load(j):
        return state(paths[j],(j+1)*32)
    probe,defect = wake_probe_map(d.space)
    audit = TractionAudit(d.space,d.case)
    dense_by_step = {v['step']:v for v in dense}
    errors = []
    residuals = []
    for j,r in enumerate(samples):
        values = load(j)
        u,p = values['velocity'],values['pressure']
        expected = dict(**d.diag.load_components(u,p),**dict(zip(PROBES,probe@u[:,1],strict=True)))
        require(all(abs(v-r[k])<2e-13 for k,v in expected.items()),'load or probe mismatch')
        native = audit.evaluate(u,p)
        other = (native['pressure_force']+native['viscous_force']).sum(axis=0)
        errors.append(max(abs(np.r_[other,native['moment']]-[r[k] for k in ('drag','lift','moment')])))
        if r['step'] in dense_by_step:
            require(all(abs(v-r[k])<2e-13 for k,v in dense_by_step[r['step']].items()),'dense discrepancy')
        residuals.extend(read(paths[j]/'observations.json')['steps'])
    require(max(errors)<1e-11,'independent Cartesian conormal mismatch')
    info = dict(run_id=identity(config),tip=tip,steps=len(residuals),frames=len(samples),dense=len(dense),
                probe_basis_max=defect,independent_load_max=max(errors),
                maxima={k:max(abs(s[k]) for s in samples) for k in (*LIMITS,'outlet_reverse_flux')},
                max_residuals={k:max(abs(s[k]) for s in residuals)
                               for k in ('linear_residual','nonlinear_residual','weak_internal')})
    return Series(d,samples,dense,info,load)


def cached(series,path):
    """Short-lived FP64 file for tile reuse. Never a restart."""
    graph = topology(series.domain)
    values = np.memmap(path,mode='w+',shape=(len(series.samples),series.domain.quality['dofs']),dtype='f8')
    for j in range(len(series.samples)):
        a = series.state(j)
        values[j] = pack(graph,a['velocity'],a['pressure'])
        u,p = unpack(graph,values[j])
        require(np.array_equal(u,a['velocity']) and np.array_equal(p,a['pressure']),'round trip')
    values.flush()
    def load(j):
        u,p = unpack(graph,values[j])
        return dict(velocity=u,pressure=p)
    return Series(series.domain,series.samples,series.dense,series.info,load)


def table(path,rows):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def unit(key):
    if key.endswith('timing'):
        return 'ms'
    if key.endswith('velocity') or key in PROBES:
        return 'm/s'
    if key.endswith('pressure') or key=='outlet_reverse_flux':
        return 'm2/s2' if key.endswith('pressure') else 'm2/s'
    return '1'


def changes(values,key):
    coarse,f,r,h = values
    timing = key.endswith('timing')
    loose = 12. if timing else .015
    claimed = timing or key in OUTPUTS
    row = dict(zip(PAIRS,values,strict=True))
    row.update(improvement=None,relative_improvement=None,ratio=None,margin=None,
               worst_margin=None,decision='INCONCLUSIVE',trend='inconclusive')
    if any(v is None or not np.isfinite(v) for v in values):
        return row
    ratio = h/coarse if coarse>1e-10 else None
    row.update(improvement=coarse-h,relative_improvement=None if ratio is None else 1-ratio,
               ratio=ratio,trend='near zero' if ratio is None else
               'contracting' if ratio<1 else 'unchanged' if ratio==1 else 'growing')
    if claimed:
        row.update(margin=loose-h,worst_margin=loose-max(f,r,h),decision=screen(max(f,r,h),timing))
        # No arithmetic reduction can convert an out-of-screen witness into a pass.
        if coarse>loose and ratio is not None and ratio>=.9 and row['decision']!='FAILED':
            row.update(decision='INCONCLUSIVE')
    return row


def summary(scores,out,scope='paired spatial screen at 1.25 ms only'):
    entries = []
    for window in ('full','startup','late'):
        for k in scores['layout']['rms'][window]:
            vals = [scores[name]['rms'][window][k] for name in PAIRS]
            entries.append(dict(window=window,quantity=k,units=unit(k),**changes(vals,k)))
    for clock in ('primary','dense'):
        vals = [scores[name][clock]['worst_ms'] for name in PAIRS]
        entries.append(dict(window=clock,quantity='lift.timing',units='ms',**changes(vals,'lift.timing')))
    table(out/'convergence_summary.csv',entries)
    eligibility = []
    for q in OUTPUTS+['lift.timing']:
        rows = [r for r in entries if r['quantity']==q]
        verdict = max((r['decision'] for r in rows),key=['QUALIFIED_STRICT','QUALIFIED_LOOSE',
                                                        'INCONCLUSIVE','FAILED'].index)
        eligibility.append(dict(quantity=q,status=verdict,scope=scope))
    for q,v,note in [('wake.timing','INCONCLUSIVE','no frozen probe timing tolerance'),
                     ('conservation','QUALIFIED_STRICT','returned states only'),
                     ('native-field supervision','BLOCKED','geometry, clock and learning gates open'),
                     ('query-mesh delivery','FAILED','historical Q32/V32, H1 transfer NOT_TESTED')]:
        eligibility.append(dict(quantity=q,status=v,scope=note))
    table(out/'numerical_eligibility.csv',eligibility)
    return entries


def pair_score(left,right,wall_left,wall_right,work,*,nested=False,owner=None):
    """One unshifted score, with an independent mass witness on nested pairs."""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        a = cached(left,Path(tmp)/'left')
        b = cached(right,Path(tmp)/'right')
        score = compare(a,b,block=3500)
        score['region_witness'] = sensitivity(a,b)
        score['wall_rms'] = wall_rms(wall_left,wall_right)
        score['probe_sensitivity'] = window_fits(a,b)
        score['event_context'] = context(a,b,score['dense'])
        score['late_dense_summary'] = late_summary(a,b)
        if nested:
            from .nested import bulk
            witness = bulk(a,b,owner=owner)
            tested = np.array([[r['bulk.velocity'],r['bulk.pressure']]
                               for r in score['history']])
            max_diff = np.max(abs(witness-tested),axis=0)
            require(max(max_diff)<1e-11,'nested or overlay error')
            score['nested_max_abs'] = max_diff.tolist()
        del a,b
    return score


def matrix(archive,work,meshes,roots,spec,out):
    out.mkdir(parents=True,exist_ok=True)
    extract(archive,work/'native')
    runs = {}
    for job in ('F32','R32'):
        runs[job] = historical(work/'native'/(job+'-1p25ms'))
        fine = job+'-H1'
        runs[fine] = trajectory(fine,meshes/fine/'mesh.msh',roots[fine],spec)
    walls = {k:wall(v) for k,v in runs.items()}
    scores = {}
    for name,(left,right) in PAIRS.items():
        print('Scoring',left,right,flush=True)
        scores[name] = pair_score(runs[left],runs[right],walls[left],walls[right],work,
                                  nested=name in ('F','R'))
        if name=='layout':
            require(abs(scores[name]['rms']['late']['wake.velocity']-.004281150263583639)<1e-12,
                    'tiled control discrepancy')
        publish(out/(name+'.json'),scores[name])
    publish(out/'verified.json',{k:s.info for k,s in runs.items()})
    summary(scores,out)
    return runs,scores
