#!/usr/bin/env bash
# Full environment setup for simcl1n1/simcl1n2 (NVIDIA A30).
#
# Installs: Spack, Kokkos 5.1.1 (sm_80), AdaptiveCpp 25.10.0 (CUDA backend)
# Builds:   CUDA, Kokkos, SYCL bench_tiles (FP64)

set -eu

SCRIPTDIR="$(cd "$(dirname "$0")" && pwd)"
REPODIR="$(cd "$SCRIPTDIR/.." && pwd)"
SCRATCH="/data/scratch/$(whoami)"
SPACKDIR="$SCRATCH/spack"
ACPPSRC="$SCRATCH/AdaptiveCpp"
ACPPINST="$SCRATCH/adaptivecpp"
TMPDIR="$SCRATCH/tmp"

# Module path (IPVS cluster)
module use /usr/local.nfs/sgs/modulefiles 2>/dev/null || true

# Prerequisites
echo ""
echo "=== Prerequisites ==="
mkdir -p "$TMPDIR"
export TMPDIR
echo "  TMPDIR=$TMPDIR"

# Spack install + config
echo ""
echo "=== Spack ==="
if [ ! -d "$SPACKDIR" ]; then
    git clone --depth=1 -c feature.manyFiles=true https://github.com/spack/spack.git "$SPACKDIR"
fi
source "$SPACKDIR/share/spack/setup-env.sh"

# PATH is corrupted after spack source, so save and restore
SAVED_PATH="$PATH"
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

module load cuda/12.2.2 cmake/4.0.2
spack external find 2>/dev/null || true
spack external find cmake 2>/dev/null || true
spack external find cuda 2>/dev/null || true

if ! grep -q "buildable: false" ~/.spack/packages.yaml 2>/dev/null; then
    cat >> ~/.spack/packages.yaml << 'YAML'
  cuda:
    buildable: false
  cmake:
    buildable: false
YAML
fi

echo "  Spack ready at $SPACKDIR"

# Kokkos
echo ""
echo "=== Kokkos (A30 sm_80) ==="
if ! spack find kokkos +cuda 2>/dev/null | grep -q kokkos; then
    echo "  Installing Kokkos +cuda (this takes a while)..."
    spack install --deprecated kokkos target=x86_64 +cuda+cuda_lambda+wrapper cuda_arch=80
else
    echo "  Already installed"
fi
spack load kokkos
echo "  Kokkos: $(spack location -i kokkos)"

# Restore PATH after spack
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# AdaptiveCpp
echo ""
echo "=== AdaptiveCpp (v25.10.0, CUDA backend) ==="
if [ ! -f "$ACPPINST/bin/acpp" ]; then
    if [ ! -d "$ACPPSRC" ]; then
        git clone --depth=1 --branch v25.10.0 https://github.com/AdaptiveCpp/AdaptiveCpp.git "$ACPPSRC"
    fi

    # Find ld.lld
    LLD="$(which ld.lld 2>/dev/null || echo "/usr/bin/ld.lld")"
    if [ ! -f "$LLD" ]; then
        # Try to find it from the clang/17 module
        module load clang/17.0.1 2>/dev/null || true
        LLD="$(which ld.lld 2>/dev/null || echo "")"
        if [ -z "$LLD" ]; then
            echo "  [WARN]  No ld.lld found - trying without (may fail)"
            LLD_ARG=""
        else
            LLD_ARG="-DACPP_LLD_PATH=$LLD"
        fi
    else
        LLD_ARG="-DACPP_LLD_PATH=$LLD"
    fi
    module load clang/17.0.1 2>/dev/null || true
    module load cuda/12.2.2 cmake/4.0.2

    mkdir -p "$ACPPSRC/build"
    cd "$ACPPSRC/build"

    cmake "$ACPPSRC" \
        -DACPP_COMPILER_FEATURE_PROFILE=minimal \
        -DWITH_CUDA_BACKEND=ON \
        $LLD_ARG \
        -DCMAKE_INSTALL_PREFIX="$ACPPINST" \
        -DCMAKE_CXX_COMPILER=clang++ \
        -DCMAKE_C_COMPILER=clang \
        -DWITH_OPENCL_BACKEND=OFF \
        -DWITH_CPU_BACKEND=OFF \
        -DDEFAULT_TARGETS="cuda:sm_80"

    make -j$(nproc) install
    echo "  AdaptiveCpp installed to $ACPPINST"
else
    echo "  Already installed at $ACPPINST"
fi
echo ""

echo "=== Build experiment targets ==="
cd "$REPODIR"

# Restore PATH properly for CUDA + kokkos + gcc
export PATH="/usr/local.nfs/sw/cuda/cuda-12.2.2/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
module purge 2>/dev/null || true
module use /usr/local.nfs/sgs/modulefiles 2>/dev/null || true
module load cuda/12.2.2 cmake/4.0.2
source "$SPACKDIR/share/spack/setup-env.sh" 2>/dev/null || true
spack load kokkos 2>/dev/null || true
export PATH="/usr/local.nfs/sw/cuda/cuda-12.2.2/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PATH="$ACPPINST/bin:$PATH"
export TMPDIR="$SCRATCH/tmp"

echo "  Building CUDA..."
cmake -B build-cuda -S . -DWITH_SYCL=OFF -DWITH_KOKKOS=OFF -DCMAKE_CUDA_COMPILER=nvcc
cmake --build build-cuda -j$(nproc) --target cuda_bench_tiles
echo "  CUDA done"

echo "  Building Kokkos..."
cmake -B build-kokkos -S . -DWITH_CUDA=OFF -DWITH_SYCL=OFF
cmake --build build-kokkos -j$(nproc) --target kokkos_bench_tiles
echo "  Kokkos done"

echo "  Building SYCL (AdaptiveCpp)..."
mkdir -p build-acpp
acpp -O3 --acpp-targets=cuda:sm_80 --gcc-toolchain=/usr/local.nfs/sw/gcc/u2204/13.2.0 \
    -o build-acpp/sycl_bench_tiles src/sycl/bench_tiles.cpp 2>&1
echo "  SYCL done"

echo ""
echo "=== Quick benchmark (1024x1024x1024) ==="
echo ""
echo "CUDA"
./build-cuda/cuda_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
echo ""
echo "Kokkos"
export LD_LIBRARY_PATH="/usr/local.nfs/sw/gcc/u2204/13.2.0/lib64:${LD_LIBRARY_PATH:-}"
./build-kokkos/kokkos_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
echo ""
echo "SYCL (AdaptiveCpp)"
LD_LIBRARY_PATH="/usr/local.nfs/sw/gcc/u2204/13.2.0/lib64:$ACPPINST/lib" \
    ./build-acpp/sycl_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
