"""Durable supplied-mesh result for the provisional user contract."""
import json
from time import perf_counter
import numpy as np
from physgraph.experiments.stage3b.seals import record,publish,read
from physgraph.io.flow_archive import _atomic


class UserDelivery:
    def begin(self,domain):
        self.domain=domain
        self.rows=[]
        self.velocity=[]
        self.pressure=[]

    def append(self,step,velocity,pressure,diagnostics):
        self.rows.append(dict(step=step,diagnostics=diagnostics))
        self.velocity.append(velocity)
        self.pressure.append(pressure)

    def finish(self,root):
        tick=perf_counter()
        d=self.domain
        indices=np.asarray([r['step'] for r in self.rows])
        fields=dict(steps=indices,times=indices*d.case.dt,
                    velocity=np.stack(self.velocity),pressure=np.stack(self.pressure),
                    points=d.space.points,cells=d.space.cells,vertices=d.mesh.nodes,
                    triangles=d.mesh.triangles,boundary_edges=d.mesh.boundary_edges,
                    boundary_tags=d.mesh.boundary_edge_tags,
                    metadata=json.dumps(dict(schema=1,trajectory=d.contract,request=d.case.spec,
                                             history=self.rows),allow_nan=False))
        packed=perf_counter()
        path=root/'result.npz'
        _atomic(path,lambda stream: np.savez(stream,**fields))
        written=perf_counter()
        publish(root/'receipt.json',dict(schema=1,output='user/v1',file=record(path),frames=len(indices)))
        self.cost=dict(packing_s=packed-tick,serialize_durable_s=written-packed,
                       hash_and_receipt_s=perf_counter()-written)
        self.fields=fields


def verify_user(root,domain,expected):
    """Compare to sealed native inputs after the measured request."""
    path=root/'result.npz'
    receipt=read(root/'receipt.json')
    if receipt['file']!=record(path) or receipt['frames']!=len(expected):
        raise ValueError('invalid delivered file receipt')
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']))
        if meta['trajectory']!=domain.contract or meta['request']!=domain.case.spec:
            raise ValueError('delivered contract differs')
        maps=dict(points=domain.space.points,cells=domain.space.cells,vertices=domain.mesh.nodes,
                  triangles=domain.mesh.triangles,boundary_edges=domain.mesh.boundary_edges,
                  boundary_tags=domain.mesh.boundary_edge_tags)
        if any(not np.array_equal(data[k],v) for k,v in maps.items()):
            raise ValueError('delivered mesh or basis differs')
        for key, source_key in [('velocity','velocity'),('pressure','pressure'),
                                ('times','time'),('steps','step')]:
            if not np.array_equal(data[key],np.stack([a[source_key] for a,_ in expected])):
                raise ValueError('delivered field or clock differs: '+key)
        if any(data[k].dtype!=np.float64 for k in ('velocity','pressure','times')):
            raise ValueError('unexpected delivered precision')
        if meta['history']!=[dict(step=int(a['step']),diagnostics=r['diagnostics']) for a,r in expected]:
            raise ValueError('delivered load or diagnostics differ')
