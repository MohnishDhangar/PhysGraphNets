#!/usr/bin/env bash
# Configure a pinned, isolated PETSc build. This command does not install it.
set -euo pipefail
source_dir="$(realpath "${1:?PETSc v3.25.6 source directory}")"
prefix="$(realpath -m "${2:?new installation prefix}")"
backend="${3:?choose cuda, hip, kokkos-cuda, or kokkos-hip}"
toolkit="$(realpath "${4:?local CUDA or ROCm SDK directory}")"
architecture="${5:?CUDA architecture number or HIP gfx target}"
[[ ! -e "$prefix" ]]
[[ "$(git -C "$source_dir" describe --tags --exact-match HEAD)" == v3.25.6 ]]
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]]
case "$backend" in
  cuda|kokkos-cuda)
    [[ "$architecture" =~ ^[0-9]+$ ]]
    accelerator=(--with-cuda=1 "--with-cuda-dir=$toolkit" "--with-cuda-arch=$architecture")
    ;;
  hip|kokkos-hip)
    [[ "$architecture" =~ ^gfx[0-9a-f]+$ ]]
    accelerator=(--with-hip=1 "--with-hip-dir=$toolkit" "--with-hip-arch=$architecture")
    ;;
  *) echo "Unsupported PETSc backend" >&2; exit 2 ;;
esac
kokkos=()
if [[ "$backend" == kokkos-* ]]; then
  kokkos=(--download-kokkos --download-kokkos-kernels)
fi
cd "$source_dir"
./configure "PETSC_ARCH=arch-stage3-$backend" "--prefix=$prefix" \
  --with-precision=double --with-scalar-type=real --with-64-bit-indices=0 \
  --with-shared-libraries=1 --with-debugging=0 --download-fblaslapack \
  --download-mpich "${accelerator[@]}" "${kokkos[@]}"
