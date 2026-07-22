#!/usr/bin/env bash

# Collect comparable Nsight Systems traces for CUDA, AdaptiveCpp, and Kokkos
# on the NVIDIA A30. Run inside an allocated simcl1n1 or simcl1n2 shell.

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MACHINE="$(hostname -s)"

case "$MACHINE" in
    simcl1n1|simcl1n2) ;;
    *)
        echo "ERROR: Expected an A30 allocation on simcl1n1 or simcl1n2, got $MACHINE" >&2
        if [ "${ALLOW_NON_A30:-0}" != "1" ]; then
            exit 1
        fi
        ;;
esac

: "${N:=4096}"
: "${TILES:=16 32}"
: "${MODELS:=cuda sycl kokkos}"
: "${BASELINE_WARMUP:=1}"
: "${BASELINE_RUNS:=3}"
: "${RESUME:=0}"

STAMP="$(date +%Y%m%d-%H%M%S)"
: "${OUTDIR:=$REPO_DIR/results/profiling/raw-runs/nsys-a30-$STAMP}"
mkdir -p "$OUTDIR"

exec > >(tee -a "$OUTDIR/profile.log") 2>&1

module use /usr/local.nfs/sgs/modulefiles 2>/dev/null || true
module load cuda/12.2.2 2>/dev/null || true

if ! command -v nsys >/dev/null 2>&1; then
    echo "ERROR: nsys is not available after loading cuda/12.2.2" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi is unavailable" >&2
    exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
if [[ "$GPU_NAME" != *A30* ]] && [ "${ALLOW_NON_A30:-0}" != "1" ]; then
    echo "ERROR: Expected NVIDIA A30, found $GPU_NAME" >&2
    exit 1
fi

{
    echo "timestamp=$(date --iso-8601=seconds)"
    echo "host=$MACHINE"
    echo "slurm_job_id=${SLURM_JOB_ID:-interactive}"
    echo "n=$N"
    echo "tiles=$TILES"
    echo "models=$MODELS"
    echo "experiment_commit=$(git -C "$REPO_DIR" rev-parse HEAD)"
    echo
    nvidia-smi \
        --query-gpu=name,uuid,compute_cap,memory.total,driver_version,pstate,clocks.current.sm,clocks.current.memory,power.limit \
        --format=csv
    echo
    nsys --version
    echo
    module list 2>&1 || true
} > "$OUTDIR/metadata.txt"

echo "Tracing $GPU_NAME on $MACHINE"
echo "Output: $OUTDIR"
echo "N=$N"
echo "Tiles: $TILES"
echo "Models: $MODELS"
echo "Resume completed cases: $RESUME"

configure_model() {
    local model=$1
    RUN_ENV=(env)

    case "$model" in
        cuda)
            BIN="$REPO_DIR/build-cuda/cuda_bench_tiles"
            RUN_ENV+=("LD_LIBRARY_PATH=/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}")
            ;;
        sycl)
            BIN="$REPO_DIR/build-acpp/sycl_bench_tiles"
            RUN_ENV+=("LD_LIBRARY_PATH=/usr/local.nfs/sw/gcc/u2204/13.2.0/lib64:/data/scratch/$(whoami)/adaptivecpp/lib:/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}")
            ;;
        kokkos)
            BIN="$REPO_DIR/build-kokkos/kokkos_bench_tiles"
            RUN_ENV+=("LD_LIBRARY_PATH=/usr/local.nfs/sw/cuda/cuda-12.2.2/lib64:${LD_LIBRARY_PATH:-}")
            ;;
        *)
            echo "ERROR: Unknown model $model" >&2
            exit 1
            ;;
    esac

    if [ ! -x "$BIN" ]; then
        echo "ERROR: Missing executable $BIN" >&2
        exit 1
    fi
}

REPORTS=(
    cuda_gpu_kern_sum
    cuda_api_sum
    cuda_gpu_mem_time_sum
    cuda_gpu_mem_size_sum
    osrt_sum
)

for model in $MODELS; do
    configure_model "$model"
    for tile in $TILES; do
        prefix="$OUTDIR/nsys_${model}_B${tile}"
        baseline="${prefix}_baseline.txt"
        report="${prefix}.nsys-rep"

        echo
        echo "=== $model, B=$tile: unprofiled baseline ==="
        if [ "$RESUME" = "1" ] && [ -s "$baseline" ]; then
            echo "Existing baseline retained"
        else
            "${RUN_ENV[@]}" "$BIN" "$N" "$N" "$N" \
                "$BASELINE_WARMUP" "$BASELINE_RUNS" "$tile" \
                > "$baseline"
        fi
        tail -n 1 "$baseline"
        if ! tail -n 1 "$baseline" | grep -q "^TILE=$tile "; then
            echo "ERROR: Baseline validation failed for $model B=$tile" >&2
            exit 1
        fi

        echo "=== $model, B=$tile: Nsight Systems ==="
        if [ "$RESUME" = "1" ] && [ -s "$report" ]; then
            echo "Existing trace retained"
        else
            nsys profile \
                --trace=cuda,osrt \
                --sample=none \
                --cpuctxsw=none \
                --cuda-memory-usage=true \
                --force-overwrite=true \
                --output="$prefix" \
                "${RUN_ENV[@]}" "$BIN" "$N" "$N" "$N" 0 1 "$tile" \
                > "${prefix}_console.txt" 2>&1
        fi

        if [ ! -s "$report" ]; then
            echo "ERROR: No report produced for $model B=$tile" >&2
            exit 1
        fi

        for summary in "${REPORTS[@]}"; do
            summary_csv="${prefix}_${summary}.csv"
            if [ "$RESUME" = "1" ] && [ -s "$summary_csv" ]; then
                echo "Existing $summary summary retained"
            else
                summary_tmp="${summary_csv}.tmp"
                if ! nsys stats \
                        --report "$summary" \
                        --format csv \
                        --force-export=true \
                        "$report" \
                        > "$summary_tmp"; then
                    rm -f "$summary_tmp"
                    echo "ERROR: nsys stats report $summary unavailable for $model B=$tile" >&2
                    exit 1
                fi
                mv "$summary_tmp" "$summary_csv"
            fi

            case "$summary" in
                cuda_gpu_mem_size_sum)
                    expected_header="Total (MB)"
                    ;;
                *)
                    expected_header="Time (%)"
                    ;;
            esac
            if ! grep -q "^${expected_header}," "$summary_csv"; then
                echo "ERROR: Invalid $summary summary for $model B=$tile" >&2
                exit 1
            fi
        done
    done
done

echo
echo "Completed A30 Nsight Systems traces: $OUTDIR"
