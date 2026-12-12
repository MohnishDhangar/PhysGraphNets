"""Compact, path-independent receipt for a local four-way investigation."""
import csv
import subprocess
import zipfile
from pathlib import Path

from .assessment import OUTPUTS, PAIRS, table
from .records import ARCHIVE, DT, PROBES, digest, identity, publish, read, require
from .resources import bytes_in
from .trajectory import completion


def event_rows(pair,score):
    for clock in ('primary','dense'):
        data = score[clock]
        if not data['matched']:
            continue  # unmatched events are retained only in the comparison JSON
        for i,(a,b) in enumerate(zip(data['candidate'],data['reference'],strict=True)):
            row = dict(pair=pair,clock=clock,event=i+1,direction=a['direction'],
                       delta_ms=data['offset_ms'][i],absolute_ms=data['absolute_ms'][i])
            for label,root in [('candidate',a),('reference',b)]:
                for key in ('time','local_abs_peak','slope_per_s','pressure_lift','viscous_lift',*PROBES):
                    row[label+'_'+key] = root[key]
            yield row


def archive_bytes(path):
    with zipfile.ZipFile(path) as z:
        return dict(bytes=path.stat().st_size,sha256=digest(path),
                    expanded_bytes=sum(member.file_size for member in z.infolist()))


def alignment(scores):
    """Cosine bound for the two corrections in a common space-time L2 norm.

    D_R - D_F = (R1-F1) - (R0-F0). Use the triangle inequality on the
    right before polarizing the left. Never apply to event offsets.
    """
    for w in ('full','startup','late'):
        for q in OUTPUTS:
            region = q.startswith(('wake.','near_body.'))
            series = [scores[label] for label in PAIRS]
            if region:
                series = [s['region_witness']['2'] for s in series]
            p,f,r,h = [s['rms'][w][q] for s in series]
            if min(f,r)<=1e-10:
                continue
            lower = max(-1.,(f*f+r*r-(p+h)**2)/(2*f*r))
            upper = min(1.,(f*f+r*r-(p-h)**2)/(2*f*r))
            require(lower<=upper+1e-10,'inconsistent norms in polarization bound')
            yield dict(window=w,quantity=q,layout=p,F=f,R=r,refined=h,
                       measure='region level 2' if region else 'native',
                       lower_cosine=lower,upper_cosine=upper)


def report(archive,work,out):
    """Use the locally validated matrix and disjoint private exports."""
    original = archive_bytes(archive)
    require(original['sha256']==ARCHIVE,'wrong control')
    mesh = read(out/'mesh_manifest.json')
    runs = read(out/'verified.json')
    scores = {name:read(out/(name+'.json')) for name in PAIRS}
    table(out/'correction_alignment.csv',list(alignment(scores)))
    rows = [row for label,pair in scores.items() for row in event_rows(label,pair)]
    if rows:
        table(out/'lift_events.csv',rows)
    with (out/'resource_measurements.csv').open() as f:
        costs = {r['job']:r for r in csv.DictReader(f) if int(r['steps'])==6400}
    storage = {}
    jobs = {}
    for key,r in runs.items():
        m = mesh[key]
        require(r['steps']==6400 and r['frames']==200 and r['dense']==2001,'incomplete run')
        jobs[key] = dict(mesh_sha256=m['mesh_sha256'],mixed_scalars=m['dofs'],
                         triangles=m['triangles'],vertices=m['nodes'],maxima=r['maxima'])
        size = storage[key] = dict(raw_primary_bytes=200*m['field_bytes'],
                         fp32_estimate_bytes=100*m['field_bytes'],graph_bytes=m['graph_bytes'])
        if key in costs:
            cfg = read(work/'pilot'/key/'resolved.json')
            rid = identity(cfg)
            require(rid==r['run_id']==costs[key]['run_id'] and cfg==read(work/'full'/key/'resolved.json')
                    and read(work/'full'/key/'complete.json')==completion(rid,r['tip']),'different history')
            export = {stage:archive_bytes(work/'private-exports'/(key+'-'+stage+'.zip'))
                      for stage in ('pilot','full')}
            sizes = [bytes_in(p) for stage in export for p in (work/stage/key).glob('segment-*')]
            require(len(sizes)==200,'missing block')
            size.update({k:int(costs[key][k]) for k in ('directory_bytes','field_compressed','history_compressed')})
            size.update(mesh_bytes=(work/key/'mesh.msh').stat().st_size,archive=export,transport_bytes=sum(v['bytes'] for v in export.values()),
                        min_checkpoint_bytes=min(sizes),max_checkpoint_bytes=max(sizes))
            jobs[key].update(run_id=rid,tip=r['tip'],independent_load_max=r['independent_load_max'])
            publish(out/(key+'-resolved.json'),cfg)
        else:
            jobs[key].update(trajectory=r['contract']['trajectory'])
            size.update(directory_bytes=r['bytes'],compressed_states=r['compressed_states'])
    capacity = {}
    per = max(s['directory_bytes']+s['graph_bytes']+s.get('mesh_bytes',0) for s in storage.values())
    for n in (60,480):
        # Transparent scenario, no claim about acceptance rates or geometry diversity.
        capacity[str(n)] = dict(primary_bytes=n*per,layout_20pct_bytes=n//5*per,
                                time_controls_10pct_bytes=n//10*per,failed_10pct_bytes=n//10*per,
                                qualification_4extra_bytes=4*per)
    publish(out/'storage.json',dict(Full=original,jobs=storage,scenarios=capacity,
             matrix_peak_KiB=max(s['peak_process_KiB'] for s in scores.values()),
             max_temporary_field_bytes=sum(storage[k]['raw_primary_bytes'] for k in PAIRS['refined'])))
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    errors = {k:dict(wake_late_m_s=s['rms']['late']['wake.velocity'],
                     near_body_full_m_s=s['rms']['full']['near_body.velocity'],
                     lift_primary_worst_ms=s['primary']['worst_ms'],lift_dense_worst_ms=s['dense']['worst_ms'])
              for k,s in scores.items()}
    files = [Path(__file__).parent/v for v in ('scoring.py','assessment.py','secondary.py','lag.py',
                                                'regions.py','nested.py','overlay.py','events.py','report.py')]
    publish(out/'experiment_manifest.json',dict(case='ellipse',dt_s=DT,arm='N1',initial='rest',
             duration_s=8,primary_s=.04,dense_start_s=5.5,full_sha256=ARCHIVE,backend='local serial CPU',
             python=read(work/'pilot'/'F32-H1'/'resolved.json')['environment']['python'],implementation_revision='41cbc1e508c1dc9ecbb5ed14201459c5b133fe64',
             report_checkout=revision,scorer={p.name:digest(p) for p in files},
             jobs=jobs,pairs_candidate_reference=PAIRS,errors=errors,
             score_sha256={name:digest(out/(name+'.json')) for name in PAIRS}))
