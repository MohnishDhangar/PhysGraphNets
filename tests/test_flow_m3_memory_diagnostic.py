"""Regression coverage for a CPU-only, bounded native profile reference."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physgraph.experiments import flow_pressure_lift as flow


def test_m3_numeric_entry_point_does_not_import_torch():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,"-c",
        "import sys; import physgraph.experiments.flow_n1_m3; assert 'torch' not in sys.modules"],
        cwd=root,env=os.environ | {"PYTHONPATH":str(root/"src"),"OPENBLAS_NUM_THREADS":"1"},
        capture_output=True,text=True,check=False)
    assert result.returncode==0,result.stderr


def test_profile_reference_retains_exact_inputs_and_solved_times(monkeypatch):
    calls=[]
    cfg=dict(reference_sha256="fixture",final_time=6.16,dense_from=4.0,
             restarts=[0.,3.,4.,5.,5.5,6.],restart_duration=.16)
    protocol=dict(reference_dt=.005)

    def mesh_reference(path, digest, keys, coarse, *, include_seeds):
        calls.append(include_seeds)
        return object(),[] if include_seeds else None

    def native_frames(path, field, indices):
        return {i:np.asarray([i, -i]) for i in indices}

    class Surface:
        def __init__(self,space,case):
            pass

        def row(self,t,u,p):
            return ({"time":t},np.stack((u,p)))

    for name,value in (("_reference",mesh_reference),("array_frames",native_frames),
                       ("taylor_hood_space",lambda mesh:mesh),("CylinderLift",Surface),
                       ("field_mass",lambda space,d:None),("OutletPressureRestriction",lambda space:None),
                       ("published_comparison",lambda *a:{"reference":{}})):
        monkeypatch.setattr(flow,name,value)
    full = flow.Reference(None,cfg,protocol)
    for start in (0,600,800,1100):
        profile = flow.Reference(None,cfg,protocol,profile_interval=(start,start+24))
        steps=set(range(max(0,start-1),start+25))
        assert set(profile.u)==steps
        assert set(profile.p)==steps-{0}
        assert set(profile.rows)==set(profile.traces)==steps-{0}
        for i in steps:
            np.testing.assert_array_equal(profile.u[i],full.u[i])
            if i:
                np.testing.assert_array_equal(profile.p[i],full.p[i])
                np.testing.assert_array_equal(profile.traces[i],full.traces[i])
                assert profile.rows[i]==full.rows[i]
    assert calls==[True,False,False,False,False]
