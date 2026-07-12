#!/usr/bin/env bash
# Full environment setup for Intel Data Center GPU Max 1100 (PVC).
# Runs on PheonixNAP type d3.g2.c1.xlarge computer with Ubuntu 22.04 LTS and sudo access.
#
# - Installs Intel GPU drivers, LLVM 17, oneAPI DPC++, intel-ocloc
# - Builds AdaptiveCpp 25.10.0 (Level Zero backend)
# - Builds Kokkos 5.1.1 (SYCL backend via DPC++)
# - Builds experiment bench_tiles targets

set -euo pipefail

SCRIPTDIR="$(cd "$(dirname "$0")" && pwd)"
REPODIR="$(cd "$SCRIPTDIR/.." && pwd)"
SCRATCH="/home/ubuntu/scratch"
TMPDIR="$SCRATCH/tmp"
ACPPSRC="$SCRATCH/AdaptiveCpp"
ACPPINST="$SCRATCH/adaptivecpp"
KOKKOSSRC="$SCRATCH/kokkos"
KOKKOSINST="$SCRATCH/kokkos-inst"

mkdir -p "$TMPDIR" "$SCRATCH"
export TMPDIR

echo "  SCRATCH=$SCRATCH"

echo "=== OS Packages & Repos ==="

echo "  Adding LLVM 17 repo..."
if [ ! -f /etc/apt/keyrings/llvm-apt.asc ]; then
    sudo mkdir -p /etc/apt/keyrings
    wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key \
        | sudo gpg --dearmor -o /etc/apt/keyrings/llvm-apt.asc
    echo "deb [signed-by=/etc/apt/keyrings/llvm-apt.asc] https://apt.llvm.org/jammy/ llvm-toolchain-jammy-17 main" \
        | sudo tee /etc/apt/sources.list.d/llvm-17.list
fi

echo "  Adding Intel GPU repo (Level Zero, OpenCL)..."
if [ ! -f /etc/apt/sources.list.d/intel-gpu-jammy.list ]; then
    wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
        | sudo gpg --dearmor --yes -o /usr/share/keyrings/intel-graphics.gpg
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy client" \
        | sudo tee /etc/apt/sources.list.d/intel-gpu-jammy.list
fi

echo "  Adding Intel oneAPI repo (DPC++ compiler)..."
if [ ! -f /etc/apt/sources.list.d/oneAPI.list ]; then
    wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | sudo gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg
    echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
        | sudo tee /etc/apt/sources.list.d/oneAPI.list
fi

sudo apt-get update

echo "  Installing packages..."
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    wget gnupg git build-essential pkg-config ninja-build \
    python3 python3-pip curl g++-14 \
    clang-17 llvm-17-dev lld-17 libomp-17-dev \
    intel-level-zero-gpu level-zero level-zero-dev \
    intel-opencl-icd intel-ocloc \
    intel-oneapi-compiler-dpcpp-cpp 2>&1 | tail -5

echo "  Installing cmake from pip..."
pip install cmake 2>&1 | tail -3
export PATH="$HOME/.local/bin:$PATH"

# Add user to render group
sudo usermod -aG render "$USER" 2>/dev/null || true

echo "Packages installed"
echo ""

echo "=== AdaptiveCpp (Level Zero backend) ==="

if [ -f "$ACPPINST/bin/acpp" ]; then
    echo "  Already installed at $ACPPINST"
    echo "  Version: $("$ACPPINST/bin/acpp" --version 2>/dev/null | head -1)"
else
    if [ ! -d "$ACPPSRC" ]; then
        echo "  Cloning AdaptiveCpp v25.10.0..."
        git clone --depth=1 --branch v25.10.0 \
            https://github.com/AdaptiveCpp/AdaptiveCpp.git "$ACPPSRC"
    else
        echo "  Source already exists at $ACPPSRC"
    fi

    mkdir -p "$ACPPSRC/build" && cd "$ACPPSRC/build"

    echo "  Configuring AdaptiveCpp with Level Zero..."
    export PATH="/usr/lib/llvm-17/bin:/usr/local/bin:/usr/bin:/bin"
    CC=clang-17 CXX=clang++-17 cmake "$ACPPSRC" \
        -DCMAKE_INSTALL_PREFIX="$ACPPINST" \
        -DWITH_LEVEL_ZERO_BACKEND=ON \
        -DWITH_OPENCL_BACKEND=OFF \
        -DWITH_CUDA_BACKEND=OFF \
        -DWITH_ROCM_BACKEND=OFF \
        -DACPP_LLD_PATH=/usr/lib/llvm-17/bin/ld.lld \
        -DCMAKE_CXX_FLAGS="-I/usr/lib/llvm-17/include" \
        -DDEFAULT_TARGETS="generic" 2>&1 | tail -20

    echo "  Building AdaptiveCpp..."
    make -j$(nproc) install 2>&1 | tail -10

    if [ ! -f "$ACPPINST/bin/acpp" ]; then
        echo "  [FAIL] acpp binary not found after build!"
        exit 1
    fi
    echo "  AdaptiveCpp installed to $ACPPINST"
fi
echo ""

# Kokkos (SYCL backend via Intel DPC++)
echo "=== Kokkos (SYCL backend via DPC++) ==="

# Source oneAPI environment for icpx
if [ -f /opt/intel/oneapi/setvars.sh ]; then
    source /opt/intel/oneapi/setvars.sh --force 2>/dev/null || true
fi

export PATH="$HOME/.local/bin:/usr/lib/llvm-17/bin:/usr/local/bin:/usr/bin:/bin"

if [ -f "$KOKKOSINST/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
    echo "  Already installed at $KOKKOSINST"
else
    if [ ! -d "$KOKKOSSRC" ]; then
        echo "  Cloning Kokkos 5.1.1..."
        git clone --depth=1 --branch 5.1.1 \
            https://github.com/kokkos/kokkos.git "$KOKKOSSRC"
    else
        echo "  Source already exists at $KOKKOSSRC"
    fi

    rm -rf "$KOKKOSSRC/build"
    mkdir -p "$KOKKOSSRC/build"
    cd "$KOKKOSSRC/build"
    echo "  Configuring Kokkos with SYCL backend (DPC++, target: Intel Max 1100 PVC)..."

    cmake "$KOKKOSSRC" \
        -DCMAKE_INSTALL_PREFIX="$KOKKOSINST" \
        -DCMAKE_CXX_COMPILER=icpx \
        -DKokkos_ENABLE_SYCL=ON \
        -DKokkos_ARCH_INTEL_PVC=ON \
        -DKokkos_ENABLE_ONEDPL=OFF \
        -DKokkos_ENABLE_TESTS=OFF \
        -DKokkos_ENABLE_EXAMPLES=OFF \
        -DCMAKE_CXX_STANDARD=17 \
        2>&1 | tail -20

    echo "  Building Kokkos..."
    cmake --build "$KOKKOSSRC/build" -j$(nproc) 2>&1 | tail -5
    cmake --install "$KOKKOSSRC/build" 2>&1 | tail -5

    if [ -f "$KOKKOSINST/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
        echo "  Kokkos installed to $KOKKOSINST"
    else
        echo "  Kokkos build failed!"
        exit 1
    fi
fi
echo ""

echo "=== Build experiment targets ==="
cd "$REPODIR"

source /opt/intel/oneapi/setvars.sh --force 2>/dev/null || true
export PATH="$HOME/.local/bin:$ACPPINST/bin:/usr/lib/llvm-17/bin:/usr/local/bin:/usr/bin:/bin"

echo "  Building Kokkos bench_tiles..."
rm -rf build-kokkos
cmake -B build-kokkos -S . -DWITH_CUDA=OFF -DWITH_SYCL=OFF \
    -DKokkos_DIR="$KOKKOSINST/lib/cmake/Kokkos" \
    -DCMAKE_CXX_COMPILER=icpx
cmake --build build-kokkos -j$(nproc) --target kokkos_bench_tiles
echo "  Kokkos bench_tiles"

echo "  Building SYCL bench_tiles..."
mkdir -p build-acpp
acpp -O3 --acpp-targets=generic -o build-acpp/sycl_bench_tiles src/sycl/bench_tiles.cpp 2>&1
echo "  SYCL bench_tiles"
echo ""

# Verification
echo "=== Quick test (1024x1024x1024) ==="
echo ""

echo "Kokkos (SYCL/DPC++)"
source /opt/intel/oneapi/setvars.sh --force 2>/dev/null || true
./build-kokkos/kokkos_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
echo ""

echo "SYCL (AdaptiveCpp)"
./build-acpp/sycl_bench_tiles 1024 1024 1024 2>&1 | grep -E 'naive|TILE='
echo ""

echo "=== Verification ==="
echo -n "  AdaptiveCpp: "
"$ACPPINST/bin/acpp" --version 2>/dev/null | head -1 || echo "not found"

echo -n "  Kokkos: "
if [ -f "$KOKKOSINST/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
    echo "installed"
    grep -E 'Kokkos_ENABLE_SYCL|KOKKOS_ARCH' \
        "$KOKKOSINST/lib/cmake/Kokkos/KokkosConfig.cmake" 2>/dev/null | head -3 || true
else
    echo "not found [FAIL]"
fi

echo -n "  DPC++: "
icpx --version 2>/dev/null | head -1 || echo "not found"

echo -n "  Level Zero devices: "
sycl-ls 2>/dev/null | grep -c "level_zero" || echo "0"

echo ""
echo "=== Setup complete! ==="
