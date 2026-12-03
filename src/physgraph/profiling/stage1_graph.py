"""Inference-only graph timings on verified native DFG geometry."""
import copy
import platform
import resource
from statistics import median
from time import perf_counter

from physgraph.datasets.flow_pignn import FlowMeshSample
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def profile(level, width, device, repeats, threads=1):
    import torch

    from physgraph.models.flow_pignn import FlowGraphBatch
    from physgraph.models.mixed_correction_graph import MixedCorrectionGraph

    if device not in ('cpu','cuda') or not 1 <= repeats <= 30 or not 1 <= threads <= 6:
        raise ValueError('invalid device, repeat count or CPU allocation')
    torch.set_num_threads(threads)
    torch.manual_seed(763)
    gpu = device == 'cuda'
    if gpu and not torch.cuda.is_available():
        raise RuntimeError('no CUDA/HIP device in this runtime')
    started = perf_counter()
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case, level)
    sample = FlowMeshSample(mesh, physical_id=case.name, length=case.length, speed=case.peak_speed,
                            viscosity=case.viscosity, boundary_velocity=case.boundary_velocity)
    batch = FlowGraphBatch(sample, pressure_datum='natural_traction')
    model = MixedCorrectionGraph(width=width).eval()
    features = torch.randn(sample.nu,22,dtype=torch.float64)
    setup_s = perf_counter()-started
    with torch.inference_mode():
        expected = model(batch, features)
        transfer_s = 0.
        if gpu:
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            batch = copy.copy(batch)
            for name, value in vars(batch).items():
                if torch.is_tensor(value):
                    setattr(batch,name,value.to(device))
            model = model.to(device)
            features = features.to(device)
            torch.cuda.synchronize()
            transfer_s = perf_counter()-start
        walls = []
        for _ in range(repeats):
            start = perf_counter()
            actual = model(batch, features)
            if gpu:
                torch.cuda.synchronize()
            walls.append(perf_counter()-start)
        start = perf_counter()
        delta = [float((left.cpu()-right).abs().max()) for left, right in zip(actual, expected, strict=True)]
        output_s = perf_counter()-start
    if max(delta) > 1e-10:
        raise ValueError(f'CPU and selected device graph outputs differ {delta}')
    gpu_info = (dict(name=torch.cuda.get_device_name(), total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                     allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                     reserved_peak_bytes=torch.cuda.max_memory_reserved()) if gpu else None)
    return dict(scope='synthetic current-correction features, untrained float64 forward inference', level=level,
                width=width, threads=threads, nodes=sample.nu, directed_edges=batch.src.numel(),
                dtype='float64', torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
                python=platform.python_version(), host=platform.processor(), device=device, gpu=gpu_info,
                setup_s=setup_s, transfer_s=transfer_s, output_s=output_s, timings_s=walls,
                median_warm_s=median(walls[1:] or walls), max_abs_difference=delta,
                host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
