"""Manufactured case construction shared by scalar experiment drivers."""
from physgraph.datasets.pignn import build_instance


def case_meshes(row, n, *, observation=True):
    identity,mesh,case = build_instance(row['specification'],n)
    if identity != row['identity']:
        raise ValueError('instance differs from the declared physical identity')
    observed = None
    if observation and row['family'] in ('square','graded_square'):
        observed = mesh if n == 5 else build_instance(row['specification'],5)[1]
    return mesh,case,observed


def inference_inputs(row, observed):
    return dict(family=row['family'],boundary_mode=row['category'],observation_mesh=observed)
