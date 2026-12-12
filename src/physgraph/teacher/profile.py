"""Same-host whole-request timings and an optimistic persistence/check floor."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from physgraph.experiments.stage3b.seals import publish
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.graph.mesh import build_graph
from .case import Channel
from .trajectory import Domain,frame,run


def profile(spec,mesh,output):
    output.mkdir(parents=True)
    trials=[]
    case=Channel(spec)
    for i in range(3):
        for mode in ('cold','warm'):
            start=perf_counter()
            if mode=='cold':
                case=Channel(spec)
                domain=Domain(case,mesh)
            setup=perf_counter()-start
            root=output/f'{mode}-{i}'
            receipt=run(case,mesh,root,domain=domain)
            elapsed=perf_counter()-start
            # Components inherited by a path producing the same native histories
            # and sealed outputs on the supplied mesh. No offline transfer.
            floor=receipt['diagnostic_s']+receipt['frame_write_s']
            trials.append(receipt | dict(mode=mode, repeat=i, whole_s=elapsed, domain_setup_s=setup,
                                         online_floor_s=floor, upper_bound=elapsed/floor))
    start=perf_counter()
    build_graph(domain.mesh)
    graph_s=perf_counter()-start
    start=perf_counter()
    project=PrescribedTraceVelocityProjection(domain.diag.ops,domain.diag.fixed)
    proj_setup_s=perf_counter()-start
    impose_s=project_s=0.
    for row in range(round(case.cadence/case.dt),round(case.duration/case.dt)+1,round(case.cadence/case.dt)):
        data=frame(root,row,domain.contract)
        for name,at in [('velocity',float(data['time'])),('older',float(data['older_time']))]:
            u=data[name].copy()
            start=perf_counter()
            for tag,ids in domain.diag.trace.prescribed.items():
                u[ids]=case.boundary_velocity[tag](domain.space.points[ids],at)
            impose_s+=perf_counter()-start
            start=perf_counter()
            corrected=project.project(u)
            project_s+=perf_counter()-start
            if not np.allclose(corrected,u,rtol=0,atol=1e-10):
                raise ValueError('profile replay changed a weakly continuous field')
    publish(output/'profile.json',dict(trials=trials,geometry_features_graph_s=graph_s,
            imposed_trace_s=impose_s,projection_s=project_s,projection_setup_s=proj_setup_s,
            inference='unmeasured',transfer='zero for native output on supplied mesh',
            floor='diagnostics and sealed frame persistence only',qualified_classical='UNSET'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('case','mesh','out'): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    profile(args.case,args.mesh,args.out)
