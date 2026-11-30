"""Tiny separately allocated D0 smoke for graph features, gradients and checkpoint replay."""
from dataclasses import asdict, replace
import resource
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from physgraph.datasets.flow_pignn import identity
from physgraph.datasets.mixed_corrections import freeze_splits, read_system, write_system
from physgraph.experiments.flow_n1_m3 import _atomic, _json
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.io.manifest import environment_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256


def train_smoke(output, device):
    import torch
    from physgraph.models.mixed_correction_graph import GraphCorrectionInitializer, MixedCorrectionGraph

    start = perf_counter()
    torch.manual_seed(5211)
    torch.set_num_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("requested CUDA-device smoke has no available Torch device")
    case = CylinderFlowCase()
    cases = [replace(case,peak_speed=1.42),replace(case,peak_speed=1.55)]
    ids = [identity(asdict(c)) for c in cases]
    splits = output/"split.json"
    freeze_splits(splits,[(ids[0],"train",False),(ids[1],"validation",False),
                         (identity(asdict(case)),"test",True)])
    torch_device = torch.device(device)
    model = MixedCorrectionGraph(width=8).to(torch_device)
    examples = []
    manifest = []
    # Two solved current systems from each of two distinct physical cases.
    for split, problem in zip(("train","validation"),cases,strict=True):
        solver = PreparedWakeStep(cylinder_flow_mesh(problem,2),problem,.005,"N1")
        prepared = GraphCorrectionInitializer(solver,problem,model,device=device)

        def capture(system):
            indptr,indices,values = system.matrix.getValuesCSR()
            native = spsolve(csr_matrix((values,indices,indptr),shape=system.matrix.getSize()),system.right_hand_side)
            native[system.fixed] = 0.
            path = output/f"{split}_{system.step:02}.npz"
            entry = write_system(path,system,problem,native,splits)
            manifest.append(entry)
            verified = read_system(path,entry["sha256"],splits)
            examples.append((split,prepared.graph,prepared.features(system),
                             torch.from_numpy(verified["target"][prepared.velocity]).to(torch_device),
                             torch.from_numpy(verified["target"][prepared.pressure]).to(torch_device)))
            return system.guess(np.zeros(system.shape))

        solver.correction_initializer = capture
        for i in range(2):
            record = solver.step(refresh_preconditioner=i==0)
            if "learned_attempt" in record:
                raise ValueError("current system capture failed during D0 smoke")
    train = [e for e in examples if e[0]=="train"]
    val = [e for e in examples if e[0]=="validation"]
    scales = [max(torch.cat([example[j].reshape(-1) for example in train]).square().mean().sqrt().item(),1e-15)
              for j in (3,4)]
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    epochs = []
    for _ in range(2):
        for _,graph,x,u,p in train:
            optimizer.zero_grad(set_to_none=True)
            up,pp = model(graph,x)
            loss = (up-u/scales[0]).square().mean()+(pp-p/scales[1]).square().mean()
            loss.backward()
            gradients = [param.grad for param in model.parameters()]
            gradient_norm = sum(g.square().sum().item() for g in gradients if g is not None)**.5
            if not np.isfinite([loss.item(),gradient_norm]).all() or gradient_norm==0.:
                raise ValueError("D0 weight smoke has nonfinite or missing gradients")
            optimizer.step()
            epochs.append(dict(loss=loss.item(),gradient_norm=gradient_norm))
    checkpoint = output/"checkpoint.pt"
    torch.save(dict(schema=1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    output_scales=scales,split_sha256=_json(splits)["sha256"]),checkpoint)
    restored = MixedCorrectionGraph(width=8).to(torch_device)
    payload = torch.load(checkpoint,map_location=torch_device,weights_only=True)
    restored.load_state_dict(payload["model"])
    if payload["output_scales"]!=scales or not payload["optimizer"]["state"]:
        raise ValueError("D0 checkpoint lost normalization or optimizer state")
    validation = []
    with torch.inference_mode():
        for _,graph,x,u,p in val:
            original,replay = model(graph,x),restored(graph,x)
            if not all(torch.equal(a,b) for a,b in zip(original,replay,strict=True)):
                raise ValueError("D0 checkpoint changed held-out graph predictions")
            value = (replay[0]*scales[0]-u).square().mean()+(replay[1]*scales[1]-p).square().mean()
            validation.append(value.sqrt().item())
    dataset = dict(schema=1,stage="D0_engineering_only",split_sha256=_json(splits)["sha256"],
                   examples=manifest,normalization=dict(source="train",output_scales=scales))
    _atomic(output/"dataset_index.json",dataset)
    metrics = dict(stage="D0",status="completed",environment=environment_manifest(),device=device,
                   case_ids=ids,mesh_level=2,steps_per_case=2,passes=epochs,
                   validation_graph_rmse=validation,checkpoint_sha256=file_sha256(checkpoint),
                   sparse_index_sha256=file_sha256(output/"dataset_index.json"),
                   wall_s=perf_counter()-start,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    _atomic(output/"training_smoke.json",metrics)
    return metrics
