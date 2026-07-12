#!/usr/bin/env bash
# Full environment setup for simcl1n3 (AMD MI210, gfx90a).
#
# Prerequisites:
#   ROCm 6.4.0 at /opt/rocm-6.4.0 (pre-installed on the cluster)
#   APT access to repo.radeon.com for rocm-llvm packages

set -euo pipefail

echo "=== simcl1n3 (AMD MI210, gfx90a) Full Setup ==="
echo "$(date)"

SCRIPTDIR="$(cd "$(dirname "$0")" && pwd)"
REPODIR="$(cd "$SCRIPTDIR/.." && pwd)"
SCRATCH="/data/scratch/$(whoami)"
TMPDIR="$SCRATCH/tmp"
ROCM="/opt/rocm-6.4.0"
mkdir -p "$TMPDIR"
export TMPDIR

KOKKOS_SRC="$SCRATCH/kokkos"
KOKKOS_INST="$SCRATCH/kokkos/install"
ACPPSRC="$SCRATCH/AdaptiveCpp"
ACPPINST="$SCRATCH/adaptivecpp"
LOCAL_PREFIX="$SCRATCH/local/opt/rocm-6.4.0"
ROCM_LLVM_DEV="$LOCAL_PREFIX/lib/llvm"

echo "  SCRATCH=$SCRATCH"
echo "  ROCM=$ROCM"

# Environment sanity
echo ""
echo "=== ROCm check ==="
echo -n "  ROCm: "
"$ROCM/bin/hipconfig" --version 2>/dev/null || echo "not found!"
echo -n "  GPU target: "
"$ROCM/bin/hipconfig" --target 2>/dev/null
echo -n "  hipcc: "
"$ROCM/bin/hipcc" --version 2>/dev/null | head -1 || echo "not found!"

# ROCm LLVM dev packages (for building ACPP)
echo ""
echo "=== ROCm LLVM development packages ==="
if [ ! -f "$ROCM_LLVM_DEV/lib/cmake/llvm/LLVMConfig.cmake" ]; then
    echo "  Downloading and extracting ROCm LLVM packages (926 MB + 239 MB)..."
    cd "$SCRATCH"
    apt download rocm-llvm-dev6.4.0 2>/dev/null || true
    apt download rocm-llvm6.4.0 2>/dev/null || true

    if ls rocm-llvm-dev*.deb 1>/dev/null 2>&1 && ls rocm-llvm6.4.0*.deb 1>/dev/null 2>&1; then
        mkdir -p "$SCRATCH/local"
        for deb in rocm-llvm*.deb; do
            dpkg-deb -x "$deb" "$SCRATCH/local/"
        done
        rm -f rocm-llvm*.deb

        # Symlink missing LLVM binaries from the actual ROCm install
        for f in "$ROCM/llvm/bin/"*; do
            ln -sf "$f" "$ROCM_LLVM_DEV/bin/" 2>/dev/null || true
        done
        echo "  ROCm LLVM packages ready at $ROCM_LLVM_DEV"
    else
        echo "  [FAIL] Cannot download ROCm LLVM packages - apt download failed"
        echo "  The system needs access to repo.radeon.com/rocm/apt/6.4"
        echo "  Manual: apt download rocm-llvm-dev6.4.0 rocm-llvm6.4.0"
        exit 1
    fi
else
    echo "  Already at $ROCM_LLVM_DEV"
fi

# Kokkos with HIP backend (source build)
echo ""
echo "=== Kokkos (MI210, gfx90a, HIP backend) ==="
if [ -f "$KOKKOS_INST/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
    echo "  Already installed at $KOKKOS_INST"
else
    if [ ! -d "$KOKKOS_SRC" ]; then
        echo "  Cloning Kokkos 5.1.1..."
        git clone --depth=1 -b 5.1.1 https://github.com/kokkos/kokkos.git "$KOKKOS_SRC"
    fi

    echo "  Configuring Kokkos (HIP, gfx90a)..."
    cmake -S "$KOKKOS_SRC" -B "$KOKKOS_SRC/build" \
        -DCMAKE_INSTALL_PREFIX="$KOKKOS_INST" \
        -DKokkos_ENABLE_HIP=ON \
        -DKokkos_ARCH_AMD_GFX90A=ON \
        -DCMAKE_CXX_COMPILER="$ROCM/bin/hipcc" \
        -DKokkos_ENABLE_TESTS=OFF \
        -DKokkos_ENABLE_EXAMPLES=OFF \
        -DKokkos_ENABLE_SERIAL=ON \
        -DKokkos_ENABLE_ROCTHRUST=OFF \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo 2>&1 | tail -10

    echo "  Building Kokkos (this takes a while)..."
    cmake --build "$KOKKOS_SRC/build" -j$(nproc) 2>&1 | tail -5
    cmake --install "$KOKKOS_SRC/build" 2>&1 | tail -5
    echo "  Kokkos installed to $KOKKOS_INST"
fi

# AdaptiveCpp with HIP backend
echo ""
echo "=== AdaptiveCpp (HIP backend) ==="

# Check if existing acpp has HIP backend support
ACPP_HIP_OK=false
if [ -x "$ACPPINST/bin/acpp" ]; then
    export PATH="$ACPPINST/bin:$PATH"
    export LD_LIBRARY_PATH="$ACPPINST/lib:${LD_LIBRARY_PATH:-}"
    if "$ACPPINST/bin/acpp" --help 2>/dev/null | grep -q hip; then
        ACPP_HIP_OK=true
    fi
fi

if $ACPP_HIP_OK; then
    echo "  Already installed at $ACPPINST (HIP backend ok)"
else
    if [ ! -d "$ACPPSRC" ]; then
        echo "  Cloning AdaptiveCpp v25.10.0..."
        git clone --depth=1 --branch v25.10.0 \
            https://github.com/AdaptiveCpp/AdaptiveCpp.git "$ACPPSRC"
    fi

    echo "  Configuring AdaptiveCpp (HIP backend, ROCm LLVM 19)..."
    mkdir -p "$ACPPSRC/build" && cd "$ACPPSRC/build"

    export PATH="$ROCM/llvm/bin:$PATH"

    # Need CLANG_INCLUDE_PATH + ACPP_EXPERIMENTAL_LLVM for ROCm LLVM 19
    cmake "$ACPPSRC" \
        -DCMAKE_INSTALL_PREFIX="$ACPPINST" \
        -DACPP_COMPILER_FEATURE_PROFILE=minimal \
        -DCMAKE_PREFIX_PATH="$ROCM" \
        -DCMAKE_CXX_COMPILER="$ROCM/llvm/bin/clang++" \
        -DCMAKE_C_COMPILER="$ROCM/llvm/bin/clang" \
        -DLLVM_DIR="$ROCM_LLVM_DEV/lib/cmake/llvm" \
        -DACPP_LLD_PATH="$ROCM/llvm/bin/ld.lld" \
        -DCMAKE_CXX_FLAGS="-I$ROCM_LLVM_DEV/include" \
        -DCLANG_INCLUDE_PATH="$ROCM_LLVM_DEV/lib/19/include" \
        -DACPP_EXPERIMENTAL_LLVM=ON \
        -DDEFAULT_TARGETS="hip:gfx90a" 2>&1 || exit 1

    echo "  Building AdaptiveCpp (this takes a while)..."
    make -j$(nproc) install 2>&1 || exit 1
    echo "  AdaptiveCpp installed to $ACPPINST"
fi

# Build experiment targets
echo ""
echo "=== Build experiment targets ==="
cd "$REPODIR"

echo "  Building Kokkos bench_tiles..."
rm -rf build-kokkos
cmake -B build-kokkos -S . -DWITH_CUDA=OFF -DWITH_SYCL=OFF \
    -DKokkos_DIR="$KOKKOS_INST/lib/cmake/Kokkos" \
    -DCMAKE_CXX_COMPILER="$ROCM/bin/hipcc"
cmake --build build-kokkos -j$(nproc) --target kokkos_bench_tiles
echo "  Kokkos bench_tiles done"

echo "  Building SYCL bench_tiles..."
mkdir -p build-acpp
export PATH="$ACPPINST/bin:$ROCM/llvm/bin:/usr/local/bin:/usr/bin:/bin"
acpp -O3 --acpp-targets=hip:gfx90a -o build-acpp/sycl_bench_tiles src/sycl/bench_tiles.cpp 2>&1
echo "  SYCL bench_tiles done"

# Quick test
echo ""
echo "=== Quick test (1024x1024x1024) ==="
echo ""
echo "Kokkos (HIP)"
./build-kokkos/kokkos_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
echo ""
echo "SYCL (AdaptiveCpp)"
./build-acpp/sycl_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='

# Verify
echo ""
echo "=== Verification ==="
echo -n "  hipcc: "
"$ROCM/bin/hipcc" --version 2>/dev/null | head -1 || echo "not found"
echo -n "  Kokkos: "
if [ -f "$KOKKOS_INST/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
    echo "installed"
else
    echo "not found [FAIL]"
fi
echo -n "  AdaptiveCpp: "
if [ -x "$ACPPINST/bin/acpp" ]; then
    "$ACPPINST/bin/acpp" --version 2>/dev/null | head -1 || echo "installed"
else
    echo "not found [FAIL]"
fi

echo ""
echo "=== Setup complete! ==="
