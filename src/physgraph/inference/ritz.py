"""Raw CPU float64 inference for the qualified scalar Ritz operator."""
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from physgraph.core.types import Mesh2D
from physgraph.fem.boundary import partition_boundary
from physgraph.fem.loads import P1VolumeLoad, prepare_volume_load
from physgraph.graph.ritz_basis import RitzGraph, basis_options, prepare_ritz_graph, whiten_moments
from physgraph.mesh.nonuniform import graded_square_mesh
from physgraph.models.ritz import RitzOperator
from physgraph.physics.base import EllipticProblem, ScalarFunction


SQUARES = ('square','graded_square')
_BOUNDARIES = {
    'annulus': {'inner','outer'},
    'cylinder': {'bottom','right','top','left','cylinder'},
    'airfoil': {'farfield','airfoil_upper','airfoil_lower'},
}
_NEUMANN = {
    'annulus': {'inner_neumann':{'inner'},'outer_neumann':{'outer'}},
    'cylinder': {'cylinder_neumann':{'cylinder'},'outer_neumann':{'bottom','right','top','left'}},
    'airfoil': {'airfoil_neumann':{'airfoil_upper','airfoil_lower'},'farfield_neumann':{'farfield'}},
}


def _check_mesh(mesh, problem, family, mode):
    if not isinstance(mesh,Mesh2D) or mesh.nodes.dtype != np.float64:
        raise ValueError('Ritz requires a Mesh2D with float64 coordinates')
    part = partition_boundary(mesh,problem.boundary)
    if family in SQUARES:
        if mode not in ('dirichlet','right_neumann'):
            raise ValueError(f'unsupported boundary mode {mode} for {family}')
        from physgraph.fem.boundary import exterior_edges
        edges = exterior_edges(mesh)
        right = edges[(mesh.nodes[edges,0] == 1.).all(axis=1)] if mode == 'right_neumann' else []
        if {tuple(e) for e in right} != {tuple(e) for e in part.neumann_edges}:
            raise ValueError(f'mesh partition does not match {mode}')
        return
    if family not in _BOUNDARIES or (mode != 'dirichlet' and mode not in _NEUMANN[family]):
        raise ValueError(f'unsupported mesh family and boundary mode {(family,mode)}')
    if mesh.boundary_edges is None or set(mesh.boundary_edge_tags) != _BOUNDARIES[family]:
        raise ValueError(f'expected the qualified boundary tags for {family}')
    tags = {tuple(sorted(e)):tag for e,tag in zip(mesh.boundary_edges,mesh.boundary_edge_tags)}
    required = _NEUMANN[family].get(mode,set())
    expected = {e for e,tag in tags.items() if tag in required}
    if expected != {tuple(sorted(e)) for e in part.neumann_edges}:
        raise ValueError(f'mesh partition does not match {mode}')


def _ordered_square(mesh):
    order = np.lexsort((mesh.nodes[:,0],mesh.nodes[:,1]))
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    triangles = np.sort(mapping[mesh.triangles],axis=1)
    return mesh.nodes[order],triangles[np.lexsort(triangles.T[::-1])]


def _matches_square(mesh, n, grading):
    expected = graded_square_mesh(n,grading=grading)
    x,a = _ordered_square(mesh)
    y,b = _ordered_square(expected)
    return x.shape == y.shape and np.allclose(x,y,atol=2e-13,rtol=2e-13) and np.array_equal(a,b)


def square_observation(mesh: Mesh2D, family: str, *, grading: float | None = None) -> Mesh2D:
    """Create the qualified n=5 observation mesh for a tensor-square query."""
    if family not in SQUARES:
        raise ValueError('only square families use a separate observation mesh')
    if not isinstance(mesh,Mesh2D) or mesh.nodes.dtype != np.float64:
        raise ValueError('Ritz requires a Mesh2D with float64 coordinates')
    x = np.unique(mesh.nodes[:,0])
    n = len(x)-1
    if n < 2 or not 0 < x[1] < 1:
        raise ValueError('expected a tensor mesh of the unit square')
    if grading is None:
        grading = 1. if family == 'square' else float(np.log(x[1])/np.log(1/n))
    if (family == 'square' and grading != 1.) or not _matches_square(mesh,n,grading):
        raise ValueError('query must match the declared tensor-square grading')
    return graded_square_mesh(5,grading=grading)


def _observation(mesh, problem, family, mode, observation_mesh, grading):
    _check_mesh(mesh,problem,family,mode)
    if family not in SQUARES:
        if observation_mesh is not None and observation_mesh is not mesh:
            raise ValueError('curved families must observe their query mesh')
        return mesh
    expected = square_observation(mesh,family,grading=grading)
    if observation_mesh is None:
        return expected
    _check_mesh(observation_mesh,problem,family,mode)
    x,a = _ordered_square(observation_mesh)
    y,b = _ordered_square(expected)
    if x.shape != y.shape or not np.allclose(x,y,atol=2e-13,rtol=2e-13) or not np.array_equal(a,b):
        raise ValueError('square observation mesh must match the query grading at n=5')
    return observation_mesh


def _validate_state(state, model):
    expected = model.state_dict()
    if not isinstance(state,dict) or state.keys() != expected.keys():
        raise ValueError('incompatible Ritz checkpoint model keys')
    for key,template in expected.items():
        value = state[key]
        if (not isinstance(value,torch.Tensor) or value.device.type != 'cpu'
                or value.dtype != template.dtype or value.shape != template.shape
                or not torch.isfinite(value).all()):
            raise ValueError(f'invalid CPU tensor dimensions or dtype in checkpoint field {key}')
    if not torch.equal(state['triangle'],expected['triangle']):
        raise ValueError('invalid Ritz checkpoint coefficient indices')


def _model_from_state(checkpoint, rank, width):
    with torch.random.fork_rng(devices=[]):
        model = RitzOperator(rank,width)
    _validate_state(checkpoint['model'],model)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model


def coefficients(model, matrices, loads, transforms):
    """Shared trained-map application for public and historical replay paths."""
    matrix,load = whiten_moments(matrices,loads,transforms)
    return (transforms @ model(matrix,load).unsqueeze(-1)).squeeze(-1)


def reconstruct(graph, vector):
    field = graph.operator.constrain(graph.offset+graph.basis @ vector)
    if field.dtype != torch.float64 or field.shape != graph.operator.values.shape or not torch.isfinite(field).all():
        raise ValueError('Ritz produced an invalid nodal field')
    return field


@dataclass(frozen=True)
class RitzPreparation:
    """Prepared query lift, decoder basis, and observation stiffness and load."""
    query: RitzGraph
    observation: RitzGraph
    group: tuple[str,str]
    layout: tuple[int,int,int]


@dataclass(frozen=True)
class RitzForcingPreparation:
    """Fixed geometry, diffusion, reaction and boundary data for new forcing."""
    prepared: RitzPreparation
    quadrature: P1VolumeLoad
    element_basis: torch.Tensor
    response: tuple[torch.Tensor,torch.Tensor]
    checkpoint_sha256: str


class RitzPredictor:
    """Verified Ritz checkpoint with no reference solver dependency."""

    @classmethod
    def load(cls, path, expected_sha256):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError('Ritz checkpoint SHA-256 mismatch')
        checkpoint = torch.load(BytesIO(data),map_location='cpu',weights_only=True)
        return cls._from_checkpoint(checkpoint,expected_sha256)

    @classmethod
    def _from_checkpoint(cls, checkpoint, digest):
        obj = cls()
        try:
            config = checkpoint['config']
            basis,by_family = config['basis'],config.get('family_basis',{})
            sets = (basis,*by_family.values())
            if any(set(b) != {'degree','sine_modes'} or type(b['degree']) is not int or b['degree'] < 1
                   or type(b['sine_modes']) is not int or b['sine_modes'] < 0 for b in sets):
                raise ValueError('invalid Ritz dictionary configuration')
            def rank(b):
                return b['degree']*(b['degree']+3)//2+b['sine_modes']**2
            width = config['width']
            if type(width) is not int or width < 1 or any(rank(b) > rank(basis) for b in sets):
                raise ValueError('incompatible Ritz architecture dimensions')
            obj._rank = rank(basis)
            obj._basis, obj._family_basis = basis,by_family
            obj._model = _model_from_state(checkpoint,obj._rank,width)
            obj._transforms = checkpoint['transforms']
        except (KeyError,TypeError,AttributeError) as error:
            raise ValueError('invalid Ritz checkpoint schema') from error
        if not isinstance(obj._transforms,dict) or not obj._transforms:
            raise ValueError('checkpoint requires family and boundary transforms')
        for key,transform in obj._transforms.items():
            if (not isinstance(key,tuple) or len(key) != 2 or not all(isinstance(k,str) for k in key)
                or not isinstance(transform,torch.Tensor) or transform.dtype != torch.float64
                or transform.device.type != 'cpu' or transform.shape != (obj._rank,obj._rank)
                or not torch.isfinite(transform).all() or not torch.allclose(transform,transform.T,atol=1e-11,rtol=1e-11)):
                raise ValueError(f'incompatible CPU float64 transform for {key}')
        obj.checkpoint_sha256 = digest
        return obj

    def _layout(self, family):
        layout = self._family_basis.get(family,self._basis)
        return layout['degree'],layout['sine_modes'],self._rank

    def _prepare(self, mesh, observed, problem, group):
        options = basis_options(group[0],self._basis,self._family_basis)
        query = prepare_ritz_graph(mesh,problem,**options)
        sensor = query if mesh is observed else prepare_ritz_graph(observed,problem,**options)
        return RitzPreparation(query,sensor,group,self._layout(group[0]))

    def _check_inputs(self, problem, group):
        if not isinstance(problem,EllipticProblem):
            raise ValueError('Ritz requires an EllipticProblem')
        if not all(isinstance(x,str) for x in group) or group not in self._transforms:
            raise ValueError(f'checkpoint has no transform for family and boundary mode {group}')

    @torch.no_grad()
    def prepare(self, mesh, problem, *, family, boundary_mode, observation_mesh=None, grading=None):
        group = (family,boundary_mode)
        self._check_inputs(problem,group)
        observed = _observation(mesh,problem,family,boundary_mode,observation_mesh,grading)
        return self._prepare(mesh,observed,problem,group)

    @torch.no_grad()
    def prepare_forcing(self, mesh, problem, *, family, boundary_mode, observation_mesh=None, grading=None):
        """Cache geometry and operators for changing the volume forcing only."""
        group = (family,boundary_mode)
        self._check_inputs(problem,group)
        observed = _observation(mesh,problem,family,boundary_mode,observation_mesh,grading)
        zero = replace(problem,forcing=lambda points:np.zeros(len(points)))
        prepared = self._prepare(mesh,observed,zero,group)
        quadrature = prepare_volume_load(observed)
        element_basis = prepared.observation.basis[prepared.observation.operator.triangles]
        transform = self._transforms[group][None]
        stiffness,_ = whiten_moments(prepared.observation.stiffness[None],prepared.observation.load[None],transform)
        response = self._model.response(stiffness)
        return RitzForcingPreparation(prepared,quadrature,element_basis,response,self.checkpoint_sha256)

    def _field(self, prepared, load):
        if prepared.group not in self._transforms or prepared.layout != self._layout(prepared.group[0]):
            raise ValueError('prepared Ritz basis and checkpoint are incompatible')
        transform = self._transforms[prepared.group]
        vector = coefficients(self._model,prepared.observation.stiffness[None],load[None],transform[None])[0]
        return reconstruct(prepared.query,vector).numpy()

    @torch.no_grad()
    def predict_prepared(self, prepared: RitzPreparation) -> np.ndarray:
        return self._field(prepared,prepared.observation.load)

    @torch.no_grad()
    def predict_forcing(self, cache: RitzForcingPreparation, forcing: ScalarFunction) -> np.ndarray:
        if cache.checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError('forcing cache belongs to a different Ritz checkpoint')
        local = torch.from_numpy(cache.quadrature.element_loads(forcing))
        projected = torch.einsum('ei,eij->j',local,cache.element_basis)
        load = cache.prepared.observation.load+projected
        transform = self._transforms[cache.prepared.group][None]
        whitened_load = (transform @ load[None,:,None]).squeeze(-1)
        vector = (transform @ self._model.apply_response(cache.response,whitened_load).unsqueeze(-1))[0,:,0]
        return reconstruct(cache.prepared.query,vector).numpy()

    def predict(self, mesh, problem, **kwargs) -> np.ndarray:
        return self.predict_prepared(self.prepare(mesh,problem,**kwargs))
