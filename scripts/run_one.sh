#!/usr/bin/env bash
# Run a single benchmark config and append to results/measurements.csv
#
# Usage: run_one.sh <model> <size> <tile> <warmup> <inner>
#   model: cuda|kokkos|sycl
#   size: matrix size (M=N=K)
#   tile: size for both tile size dimensions
#   warmup: warmup iterations
#   inner: timed inner iterations

set -euo pipefail

if [ $# -ne 5 ]; then
    echo "Usage: $0 <model> <size> <tile> <warmup> <inner>" >&2
    exit 1
fi

MODEL=$1
SIZE=$2
TILE=$3
WARMUP=$4
INNER=$5

# Machine identification
MACHINE=$(hostname -s)
case "$MACHINE" in
    simcl1n1|simcl1n2) GPU="NVIDIA A30" ;;
    simcl1n3) GPU="AMD MI210" ;;
    d3-g2-c1-xlarge-us-e1|intel-server) GPU="Intel Max 1100" ;;
    *) GPU="Unknown" ;;
esac

# Binary path and environment per model
REPODIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN=""
EXTRA_ENV=""

case "$MACHINE" in
    simcl1n1|simcl1n2)  # A30
        case "$MODEL" in
            cuda)
                BIN="$REPODIR/build-cuda/cuda_bench_tiles"
                EXTRA_ENV="LD_LIBRARY_PATH=/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}"
                MODEL_LABEL="CUDA"
                ;;
            kokkos)
                BIN="$REPODIR/build-kokkos/kokkos_bench_tiles"
                EXTRA_ENV="LD_LIBRARY_PATH=/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}"
                MODEL_LABEL="Kokkos"
                ;;
            sycl)
                BIN="$REPODIR/build-acpp/sycl_bench_tiles"
                EXTRA_ENV="LD_LIBRARY_PATH=/usr/local.nfs/sw/gcc/u2204/13.2.0/lib64:/data/scratch/mllmanhk/adaptivecpp/lib:/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}"
                MODEL_LABEL="SYCL ACPP"
                ;;
        esac
        ;;
    simcl1n3)  # MI210
        case "$MODEL" in
            kokkos)
                BIN="$REPODIR/build-kokkos/kokkos_bench_tiles"
                MODEL_LABEL="Kokkos"
                ;;
            sycl)
                BIN="$REPODIR/build-acpp/sycl_bench_tiles"
                EXTRA_ENV="PATH=/data/scratch/mllmannhk/adaptivecpp/bin:/opt/rocm-6.4.0/llvm/bin:/usr/local/bin:/usr/bin:/bin"
                MODEL_LABEL="SYCL ACPP"
                ;;
        esac
        ;;
    d3-g2-c1-xlarge-us-e1|intel-server)  # Intel
        case "$MODEL" in
            kokkos)
                BIN="$REPODIR/build-kokkos/kokkos_bench_tiles"
                MODEL_LABEL="Kokkos"
                ;;
            sycl)
                BIN="$REPODIR/build-acpp/sycl_bench_tiles"
                MODEL_LABEL="SYCL ACPP"
                ;;
        esac
        # Source oneAPI if not already initialized
        if [ -z "${ONEAPI_ROOT:-}" ]; then
            set +u
            source /opt/intel/oneapi/setvars.sh --force 2>/dev/null 1>/dev/null || true
            set -u
        fi
        ;;
esac

if [ ! -f "$BIN" ]; then
    echo "ERROR: Binary not found: $BIN" >&2
    exit 1
fi

# File header
CSV="$REPODIR/results/measurements.csv"
if [ ! -f "$CSV" ]; then
    echo "machine,gpu,programming_model,matrix_size,tile_size,warmup,inner_runs,outer_runs,time_ms,gflops,time_std_ms,gflops_std" > "$CSV"
fi

# Run binary & show failures
set +e
if [ -n "$EXTRA_ENV" ]; then
    OUTPUT=$(env $EXTRA_ENV "$BIN" "$SIZE" "$SIZE" "$SIZE" "$WARMUP" "$INNER" "$TILE" 2>&1)
    STATUS=$?
else
    OUTPUT=$("$BIN" "$SIZE" "$SIZE" "$SIZE" "$WARMUP" "$INNER" "$TILE" 2>&1)
    STATUS=$?
fi
set -e

if [ "$STATUS" -ne 0 ]; then
    printf '%s\n' "$OUTPUT" >&2
    echo "ERROR: $MODEL benchmark exited with status $STATUS" >&2
    exit "$STATUS"
fi

LINE=$(printf '%s\n' "$OUTPUT" | tail -1)

# Parse: mode time_ms time_std gflops gflops_std
if ! read -r MODE TIME_MS TIME_STD GFLOPS GFLOPS_STD <<< "$LINE"; then
    printf '%s\n' "$OUTPUT" >&2
    echo "ERROR: Could not parse benchmark output" >&2
    exit 1
fi

# Normalize non-finite benchmark values before validating numeric fields.
sanitize() { case "$1" in nan|-nan|NaN|-NaN|inf|-inf|Inf|-Inf) echo 0 ;; *) echo "$1" ;; esac; }
TIME_MS=$(sanitize "$TIME_MS")
TIME_STD=$(sanitize "$TIME_STD")
GFLOPS=$(sanitize "$GFLOPS")
GFLOPS_STD=$(sanitize "$GFLOPS_STD")

if [[ "$MODE" != TILE=* ]] ||
   [[ ! "$TIME_MS" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
   [[ ! "$TIME_STD" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
   [[ ! "$GFLOPS" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
   [[ ! "$GFLOPS_STD" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    printf '%s\n' "$OUTPUT" >&2
    echo "ERROR: Unexpected benchmark result line: $LINE" >&2
    exit 1
fi

# Append CSV row
echo "$MACHINE,$GPU,$MODEL_LABEL,$SIZE,$TILE,$WARMUP,$INNER,1,$TIME_MS,$GFLOPS,$TIME_STD,$GFLOPS_STD" >> "$CSV"

echo "OK: $MODEL_LABEL size=$SIZE tile=$TILE w=$WARMUP i=$INNER -> $TIME_MS ms, $GFLOPS GFLOPS"
