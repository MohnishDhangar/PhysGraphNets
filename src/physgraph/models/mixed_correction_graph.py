"""Optional graph initializer for current mixed Newton corrections."""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from physgraph.datasets.flow_pignn import FlowMeshSample
from physgraph.models.flow_pignn import FlowGraphBatch, _mlp


class MixedCorrectionGraph(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.node = _mlp(22,width,width,True)
        self.edge = _mlp(3,width,width)
        self.messages = _mlp(3*width,width,width)
        self.update = _mlp(2*width,width,3)
        self.double()

    def forward(self, graph, features):
        node = self.node(features)
        edge = self.edge(graph.edge)
        messages = self.messages(torch.cat((edge,node[graph.src],node[graph.dst]),dim=1))
        aggregate = torch.zeros_like(node).index_add(0,graph.dst,messages)/graph.count
        update = self.update(torch.cat((node,aggregate),dim=1))
        return update[:,:2].masked_fill(graph.fixed[:,None],0.),update[:graph.mesh.np,2]


class GraphCorrectionInitializer:
    """Prepare cached geometry, then map each current residual into and out of the graph."""

    def __init__(self, solver, case, model, *, device="cpu", output_scales=(1.,1.)):
        start = perf_counter()
        if len(output_scales)!=2 or not all(np.isfinite(s) and s>0. for s in output_scales):
            raise ValueError("correction normalization requires two positive scales")
        self.output_scales = output_scales
        mesh = FlowMeshSample(solver.space.mesh,physical_id=case.name,length=case.length,
                              speed=case.peak_speed,viscosity=case.viscosity,
                              boundary_velocity=case.boundary_velocity)
        graph = FlowGraphBatch(mesh,pressure_datum="natural_traction")
        for name, value in vars(graph).items():
            if isinstance(value,torch.Tensor):
                setattr(graph,name,value.to(device))
        self.graph,self.model,self.device = graph,model.to(device),device
        self.identity = solver.correction_identity
        self.velocity = solver.velocity.reshape(-1,2)[solver.layout.velocity_to_canonical]
        self.pressure = solver.pressure[solver.layout.pressure_to_canonical]
        self.trace_indices = solver.fixed_mixed.copy()
        self.mesh_preparation_s = perf_counter()-start
        self.last_timings = {}

    def features(self,system):
        if system.identity!=self.identity:
            raise ValueError("current system does not match prepared graph identity")
        dtype = torch.float64
        rhs = system.right_hand_side
        trial = system.trial
        u = torch.as_tensor(trial[self.velocity],dtype=dtype,device=self.device)
        p = torch.as_tensor(trial[self.pressure],dtype=dtype,device=self.device) if system.step>1 else None
        trace = torch.as_tensor(self.graph.mesh.trace(system.time),dtype=dtype,device=self.device)
        b = np.zeros((len(self.velocity),3))
        b[:,:2] = rhs[self.velocity]
        b[:len(self.pressure),2] = rhs[self.pressure]
        scale = np.linalg.norm(rhs)
        if scale:
            b /= scale
        return torch.cat((self.graph.features(u,p,trace,system.identity.dt),
                          torch.as_tensor(b,dtype=dtype,device=self.device)),dim=1)

    def synchronized(self):
        if torch.device(self.device).type=="cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def __call__(self,system):
        started = self.synchronized()
        self.model.eval()
        with torch.inference_mode():
            features = self.features(system)
            formed = self.synchronized()
            u,p = self.model(self.graph,features)
            predicted = self.synchronized()
        result = np.empty(system.shape,dtype=np.float64)
        result[self.velocity] = self.output_scales[0]*u.cpu().numpy()
        result[self.pressure] = self.output_scales[1]*p.cpu().numpy()
        result[self.trace_indices] = 0.
        self.last_timings = dict(features_s=formed-started,inference_s=predicted-formed,
                                 native_mapping_s=self.synchronized()-predicted)
        return system.guess(result)
