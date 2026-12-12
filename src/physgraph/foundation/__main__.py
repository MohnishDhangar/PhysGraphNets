"""Research commands. Numerical definitions reside in the package modules."""
import argparse
from pathlib import Path

from . import archive, assessment, geometry, meshes, notebooks, resources, scoring, transport
from .records import read
from .trajectory import resolve, configuration
from .recovery import chain


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['replay','prepare','matrix','figures','notebooks',
                                  'package','verify','fixtures','report','rehearse','export','audit-export'])
    p.add_argument('--work',type=Path,default=Path('outputs'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--tool',default='gmsh')
    p.add_argument('--job',choices=('F32','R32','F32-H1','R32-H1'))
    p.add_argument('--diagnostic-fp32',action='store_true')
    a = p.parse_args()
    work,out = a.work,a.out
    out.mkdir(exist_ok=True,parents=True)
    spec = Path('configs/teacher/ellipse-lift.json')
    jobs = ['F32-H1','R32-H1']
    roots = {job:[work/'pilot'/job,work/'full'/job] for job in jobs}
    if a.task=='notebooks':
        notebooks.build(work)
    elif a.task=='export':
        from .export import admitted, write
        if not a.job:
            p.error('export needs --job')
        series = admitted(a.job,work,spec,a.archive)
        print(write(series,a.job,out/a.job,diagnostic_fp32=a.diagnostic_fp32))
    elif a.task=='audit-export':
        from .export import audit
        audit(a.archive,work,spec,out)
    elif a.task=='rehearse':
        from .rehearsal import rehearse
        rehearse(work,spec,out)
    elif a.task=='report':
        from .report import report
        report(a.archive,work,out)
    elif a.task=='fixtures':
        geometry.fixtures(a.tool,work/'fixtures',out)
    elif a.task=='replay':
        scoring.replay(a.archive,work,out)
    elif a.task=='prepare':
        archive.extract(a.archive,work/'native')
        meshes.prepare(work,out)
    elif a.task=='matrix':
        assessment.matrix(a.archive,work,work,roots,spec,out)
        resources.report(work,out,True)
    elif a.task=='figures':
        from physgraph.visualization import foundation as viz
        import csv
        runs = {}
        for job in jobs:
            parent = job[:3]
            runs[parent] = scoring.historical(work/'native'/(parent+'-1p25ms'))
            runs[job] = assessment.trajectory(job,work/job/'mesh.msh',roots[job],spec)
        scores = {key:read(out/(key+'.json')) for key in assessment.PAIRS}
        figures = out/'figures'
        figures.mkdir(exist_ok=True)
        viz.mesh_views({k:s.domain for k,s in runs.items()},figures)
        viz.histories(runs,scores,figures)
        viz.images(runs,figures)
        viz.contrasts(scores,figures)
        with (out/'resource_measurements.csv').open() as f:
            rows = [{**r,'steps':int(r['steps'])} for r in csv.DictReader(f)]
        viz.costs(rows,{k+'-1p25ms':s.info for k,s in runs.items() if k in ('F32','R32')},figures)
    else:
        for job in jobs:
            d = resolve(job,work/job/'mesh.msh',spec)
            _,tip,samples,dense = chain(d,configuration(d,job),roots[job],complete=True)
            print(job,tip,len(samples),len(dense))
            if a.task=='package':
                for source in roots[job]:
                    transport.result(source,out/(job+'-'+source.parent.name+'.zip'))


if __name__=='__main__':
    main()
