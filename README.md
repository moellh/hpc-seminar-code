# Code for Modern HPC Seminar Paper

Code for reproducing experiments in:
**"Evaluating Programming Models for GPU Accelerators: SYCL and Kokkos for Performance Portability versus Vendor-Specific CUDA"**.

- **Hardware**: NVIDIA A30 (`simcl1n1`/`simcl1n2`), AMD MI210 (`simcl1n3`), Intel Max 1100 (`intel-server`)
    - Further details on hardware and software details are in the paper.
- **Programming Models**: CUDA (native), SYCL (AdaptiveCpp), Kokkos
    - Implementations in `./src/{cuda,sycl,kokkos}/`
- **Kernel**: FP64 MatMul with shared-memory tiled matrices
    - **Square Tiles**: 8, 12, 16, 24, 32 per dimension.
- **Matrix Sizes**: 1024, 2048, 4096, 8192, 16384

## Paper and Slides

- **Paper** (LNCS format, 13 pages): [`docs/paper.pdf`](docs/paper.pdf)
- **Slides** of the seminar talk (July 2026): [`docs/slides.pdf`](docs/slides.pdf)

Seminar paper in the Modern HPC seminar at IPVS, University of Stuttgart, summer semester 2026.

> GPU software that targets several accelerator vendors must provide portable source code while maintaining useful performance on each device.
> This paper investigates this challenge using double-precision (FP64) tiled matrix multiplication implemented with the portable programming models SYCL (AdaptiveCpp) and Kokkos, with CUDA as the native representative.
> Five matrix sizes and five tile sizes are tested on an NVIDIA A30.
> The portable implementations also run on an AMD MI210 and Intel Max 1100.
> For 16384×16384 matrices, CUDA reaches 28.9% of the A30's vector FP64 peak, compared with 20.7% for AdaptiveCpp and 20.9% for Kokkos.
> AdaptiveCpp exceeds Kokkos by 18.5% on the MI210 and by a factor of 1.79 on the Max 1100.
> At the same size, their performance-portability scores with a separately tuned tile on every GPU are 13.51% and 9.97%, respectively.
> These results show that both framework choice and the transfer of tuning parameters affect performance portability on the tested hardware.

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
├── run_one.sh             # Run single configuration
│   # NVIDIA A30 profiling and processing
├── profile_a30.sh         # Nsight Compute collector
├── profile_nsys_a30.sh    # Nsight Systems collector
├── profile_a30_matrix.sh  # Exhaustive profiling matrix
├── summarize_ncu.py       # Compact NCU metrics
├── summarize_nsys.py      # Compact NSYS metrics
└── aggregate_a30_matrix.py # Multi-size result tables

# Results, measurements, details
results/
├── measurements.csv       # Benchmark measurements
└── profiling/             # Portable A30 profiler exports and tables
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

## Profile on NVIDIA A30

The profiling follow-up investigates why CUDA continues to benefit from tile 32 on the A30 while AdaptiveCpp and Kokkos peak at tile 16.
It compares occupancy and launch limits, compiler-generated register and shared-memory use, DRAM and L2 behavior, and scheduler stalls.

Run the Nsight Compute collector inside an allocated `simcl1n1` or `simcl1n2` shell:

```bash
bash scripts/profile_a30.sh
```

Run the Nsight Systems collector to capture application-level kernel, CUDA API, memory-operation, and operating-system runtime statistics:

```bash
bash scripts/profile_nsys_a30.sh
```

The exhaustive driver runs Nsight Compute and Nsight Systems across five matrix sizes, five tile sizes, and three implementations:

```bash
bash scripts/profile_a30_matrix.sh
```

Raw runs default to `results/profiling/raw-runs/`.
Aggregate the portable CSV exports retained in the submission into the top-level result tables with:

```bash
python3 scripts/aggregate_a30_matrix.py \
  --ncu 1024=results/profiling/raw/ncu/n1024 \
  --ncu 2048=results/profiling/raw/ncu/n2048 \
  --ncu 4096=results/profiling/raw/ncu/n4096 \
  --ncu 8192=results/profiling/raw/ncu/n8192 \
  --ncu 16384=results/profiling/raw/ncu/n16384 \
  --nsys 1024=results/profiling/raw/nsys/n1024 \
  --nsys 2048=results/profiling/raw/nsys/n2048 \
  --nsys 4096=results/profiling/raw/nsys/n4096 \
  --nsys 8192=results/profiling/raw/nsys/n8192 \
  --nsys 16384=results/profiling/raw/nsys/n16384
```

The most relevant NCU outputs are runtime, registers per thread, shared memory per block, achieved occupancy, FP64 activity, DRAM traffic, L2 hit rate, and barrier and long-scoreboard stalls.
`summarize_ncu.py` writes the compact `ncu_key_metrics.csv`.
Its long-form output retains metrics not selected for that table.
`summarize_nsys.py` condenses kernel, launch, synchronization, and memory-operation statistics.
`aggregate_a30_matrix.py` also incorporates the operating-system runtime statistics.
Large `.ncu-rep`, `.nsys-rep`, and SQLite artifacts are intentionally excluded.
