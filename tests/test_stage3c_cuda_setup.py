import os
import shutil
import subprocess
import sys

import pytest

from physgraph.experiments.stage3c.cuda_setup import library_failure, wheel_toolkit, with_libraries


def test_separate_loader_process_finds_wheel_dir(tmp_path):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("C compiler needed for loader path regression")
    host = tmp_path/"host/nvidia/test/lib"
    host.mkdir(parents=True)
    name = "libphysgraph_loader_test.so.12"
    subprocess.run([compiler,"-shared","-fPIC","-x","c","-","-o",str(host/name)],
                   input=b"int fixture(void) {return 42;}",check=True)
    env = dict(os.environ, LD_LIBRARY_PATH="")
    cmd = [sys.executable,"-c",f"import ctypes; assert ctypes.CDLL('{name}').fixture()==42"]
    assert subprocess.run(cmd,env=env,capture_output=True).returncode
    child = with_libraries(env, [tmp_path/"host"], [])
    subprocess.run(cmd,env=child,check=True)
    assert "PYTHONPATH" not in child or child["PYTHONPATH"] == env["PYTHONPATH"]


def test_wheel_dirs_win_and_nvrtc_headers_are_assembled(tmp_path):
    site = tmp_path/"site"
    for path in ["cuda_runtime/include/cuda_runtime.h","cuda_nvcc/include/crt/host_config.h",
                 "cuda_runtime/lib/libcudart.so.12","cublas/lib/libcublas.so.12"]:
        p = site/"nvidia"/path
        p.parent.mkdir(parents=True,exist_ok=True)
        p.touch()
    toolkit = wheel_toolkit(site,tmp_path/"toolkit")
    assert (toolkit/"include/crt/host_config.h").exists()
    assert (toolkit/"include/cuda_runtime.h").exists()
    paths = with_libraries({"LD_LIBRARY_PATH":"/old"}, [site], [toolkit])["LD_LIBRARY_PATH"].split(":")
    assert paths.index(str(site/"nvidia/cublas/lib")) < paths.index("/old")
    assert library_failure("ImportError: libcublas.so.12: cannot open shared object file")
    assert not library_failure("cudaErrorInsufficientDriver")
