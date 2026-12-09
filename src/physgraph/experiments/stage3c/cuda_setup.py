"""Build the child process loader path without exposing host Python packages."""
from pathlib import Path


def library_dirs(sites, toolkits):
    result = []
    for site in sites:
        for path in sorted((Path(site) / "nvidia").glob("*/lib")):
            if path.is_dir():
                result.append(str(path))
    for root in toolkits:
        for suffix in ("lib64", "targets/x86_64-linux/lib"):
            path = Path(root) / suffix
            if path.is_dir():
                result.append(str(path))
    return list(dict.fromkeys(result))


def with_libraries(env, sites, toolkits):
    previous = env.get("LD_LIBRARY_PATH", "").split(":")
    paths = library_dirs(sites, toolkits) + [s for s in previous if s]
    return dict(env, LD_LIBRARY_PATH=":".join(dict.fromkeys(paths)))


def wheel_toolkit(site, root):
    """Present the runtime headers and compiler's crt headers at one CUDA_PATH."""
    nvidia = Path(site) / "nvidia"
    runtime = nvidia / "cuda_runtime/include"
    nvcc = nvidia / "cuda_nvcc"
    if not (runtime / "cuda_runtime.h").is_file() or not (nvcc / "include/crt").is_dir():
        raise RuntimeError("The pinned CUDA runtime/compiler header wheels are incomplete")
    include = root / "include"
    include.mkdir(parents=True, exist_ok=True)
    for directory in (nvcc / "include", runtime):
        for item in directory.iterdir():
            dest = include / item.name
            if not dest.exists():
                dest.symlink_to(item)
    for name, target in (("lib64", nvidia / "cuda_runtime/lib"), ("bin", nvcc / "bin")):
        if target.is_dir() and not (root / name).exists():
            (root / name).symlink_to(target)
    return root


def library_failure(message):
    msg = message.lower()
    return any(word in msg for word in ("cannot open shared object", "undefined symbol",
               "nvrtc: error: failed to load", "cannot open source file", "cannot open include file",
               "jitify fatal error", "libnvrtc", "cuda_runtime.h", "vector_types.h"))
