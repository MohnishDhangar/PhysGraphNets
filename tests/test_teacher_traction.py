from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial import cKDTree

from physgraph.fem.stokes import taylor_hood_space
from physgraph.teacher.case import Channel
from physgraph.teacher.diagnostics import Diagnostics
from physgraph.teacher.mesh import generate
from physgraph.teacher.traction_audit import TractionAudit
from physgraph.teacher.trajectory import Domain
from physgraph.teacher.wall_projection import correction_projector,weighted_wall_derivative

SPEC=Path(__file__).resolve().parents[1]/'configs/teacher/ellipse.json'


def test_conormal_audit_is_invariant_to_numbering(tmp_path):
    case=Channel(SPEC)
    mesh=tmp_path/'mesh.msh'
    generate(case,'A',mesh)
    d=Domain(case,mesh)
    model=TractionAudit(d.space,case)
    u=np.column_stack((d.space.points[:,0]**2,d.space.points[:,1]**2))
    p=d.mesh.nodes@np.array([.5,-2.])
    before=model.evaluate(u,p)
    zero=np.zeros_like(u)
    assert_allclose(model.evaluate(zero,p)['pressure_force'].sum(axis=0),
                    -model.area*np.array([.5,-2.])/case.force_scale,atol=2e-13)
    assert_allclose(model.evaluate(zero,p*0+1)['pressure_force'].sum(axis=0),0,atol=2e-13)
    rng=np.random.default_rng(190)
    order=rng.permutation(len(d.mesh.nodes))
    inverse=np.argsort(order)
    triangles=inverse[d.mesh.triangles[rng.permutation(len(d.mesh.triangles))]][:,[1,2,0]]
    facets=rng.permutation(len(d.mesh.boundary_edges))
    new=replace(d.mesh,nodes=d.mesh.nodes[order],triangles=triangles,boundary=d.mesh.boundary[order],
                boundary_edges=inverse[d.mesh.boundary_edges[facets]],boundary_edge_tags=d.mesh.boundary_edge_tags[facets])
    space=taylor_hood_space(new)
    _,ids=cKDTree(d.space.points).query(space.points)
    after=TractionAudit(space,case).evaluate(u[ids],p[order])
    for name in ('pressure_force','viscous_force','moment'):
        assert_allclose(before[name],after[name],atol=2e-12,rtol=0)
    expected=d.diag.evaluate(u,p,0.)
    reordered=Diagnostics(space,case).evaluate(u[ids],p[order],0.)
    for name in ('drag','lift','moment'):
        assert_allclose(expected[name],reordered[name],atol=2e-13,rtol=0)
    assert_allclose([expected['drag'],expected['lift']],(before['pressure_force']+before['viscous_force']).sum(axis=0),atol=2e-13)
    assert_allclose(expected['moment'],before['moment'],atol=2e-13)


def test_wall_weight_preserves_trace_and_changes_objective(tmp_path):
    case=Channel(SPEC)
    mesh=tmp_path/'mesh.msh'
    generate(case,'A',mesh)
    d=Domain(case,mesh).diag
    raw=np.random.default_rng(3).normal(size=d.space.points.shape)
    before,after=(correction_projector(d,weight).project(raw) for weight in (0.,8e-6))
    G=weighted_wall_derivative(d)
    assert np.linalg.norm(G@(after-raw))<np.linalg.norm(G@(before-raw))
    for u in before,after:
        assert np.array_equal(u[d.fixed],raw[d.fixed])
        assert np.linalg.norm(d.ops.divergence@u.T.ravel())<1e-10


def test_query_eligibility_rejects_force_despite_bulk_pass(tmp_path):
    import csv
    from physgraph.experiments.stage3b.seals import publish
    from physgraph.teacher.eligibility import transfer_gate
    labels=tmp_path/'labels'
    score=tmp_path/'scores'
    labels.mkdir()
    score.mkdir()
    publish(labels/'contract.json',dict(kind='query_representation',trajectory='labels',source_trajectory='native'))
    publish(labels/'history.json',[dict(diagnostics=dict(time_s=i*.04,trace=0.,
        signed_net_flux=0.,weak_divergence=0.)) for i in range(1,201)])
    rows=[]
    required=['drag','lift','moment']+[f'{zone}.{field}' for zone in ('bulk','near_body','wake')
                                      for field in ('velocity','pressure')]
    for window in ('startup','full','late'):
        for quantity in required:
            for mode in ('raw','corrected'):
                rows.append(dict(candidate_id='labels',comparator_id='native',comparison='representation',
                    interval=window,quantity=f'{mode}.{quantity}',value=.031 if quantity=='drag' and mode=='corrected' else .002,
                    unit='1',strict=.01,loose=.05,statistic='unshifted RMS'))
        rows.append(dict(candidate_id='labels',comparator_id='native',comparison='representation',
                    interval=window,quantity='lift.zero_offset',value='',
                    unit='s',strict=.01,loose=.04,statistic='unmatched event sequence'))
    with (score/'qualification.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result=transfer_gate(score,labels,tmp_path/'eligibility.json')
    full={r['quantity']:r for r in result['windows']['full']['quantities']}
    assert full['bulk.velocity']['eligible']['strict']
    assert not full['drag']['eligible']['loose']
    assert not full['lift.zero_offset']['eligible']['loose']
    assert len(full)==10
