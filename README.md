# Code for Modern HPC Seminar Paper

Code for reproducing experiments in:
**"Evaluating Programming Models for GPU Accelerators: SYCL and Kokkos for Performance Portability versus Vendor-Specific CUDA"**.

- **Hardware**: NVIDIA A30 (`simcl1n2`), AMD MI210 (`simcl1n3`), Intel Max 1100 (`intel-server`)
    - Further details on hardware and software details are in the paper.
- **Programming Models**: CUDA (native), SYCL (AdaptiveCpp), Kokkos
    - Implementations in `./src/{cuda,sycl,kokkos}/`
- **Kernel**: FP64 MatMul with shared-memory tiled matrices
    - **Square Tiles**: 8, 12, 16, 24, 32 per dimension.
- **Matrix Sizes**: 1024, 2048, 4096, 8192, 16384

## Structure

> Scripts may need adaptation when used by other users and systems, since some variables are hardcoded to my environment.

```
README.md

# C++ source code for each Programming model
src/
├── cuda/bench_tiles.cu
├── sycl/bench_tiles.cpp
└── kokkos/bench_tiles.cpp
CMakeLists.txt

scripts/
│   # Setup scripts to for servers where experiments were executed
├── setup_simcl1.sh        # simcl1n{1,2} in IPVS cluster with NVIDIA A30
├── setup_simcl1n3.sh      # simcl1n3 in IPVS Cluster with AMD MI210
├── setup_intel_server.sh  # PhoenixNAP d3.g2.c1.xlarge server with Intel Max 1100
│   # Scripts for running benchmarks
├── run_all.sh             # Run all configurations
└── run_one.sh             # Run single configuration

# Results, measurements, details
results/
└── measurements.csv            # Benchmark measurements
```

## Setup & Build

Run the machine-specific setup script once.
It installs Spack/deps, builds Kokkos, AdaptiveCpp, and the benchmark binaries.

```bash
bash scripts/setup_simcl1.sh         # NVIDIA A30
bash scripts/setup_simcl1n3.sh       # AMD MI210
bash scripts/setup_intel_server.sh   # Intel Max 1100
```

## Run Measurements

Use the unified runner to execute all sizes, tiles, and programming models for the current machine.
Output is appended to `results/measurements.csv`.

```bash
bash scripts/run_all.sh
```

To run a specific configuration manually:
```bash
bash scripts/run_one.sh <model> <size> <tile> <warmup> <inner>
# For example:
bash scripts/run_one.sh cuda 8192 16 1 5
```
