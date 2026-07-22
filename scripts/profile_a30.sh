#!/usr/bin/env bash

# Collect comparable Nsight Compute reports for CUDA, AdaptiveCpp, and Kokkos
# on the NVIDIA A30. Run this inside an allocated simcl1n1/simcl1n2 shell.

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MACHINE="$(hostname -s)"

case "$MACHINE" in
    simcl1n1|simcl1n2) ;;
    *)
        echo "ERROR: Expected an A30 allocation on simcl1n1 or simcl1n2; got $MACHINE" >&2
        echo "Set ALLOW_NON_A30=1 only for a deliberate dry run on another NVIDIA host." >&2
        if [ "${ALLOW_NON_A30:-0}" != "1" ]; then
            exit 1
        fi
        ;;
esac

: "${N:=4096}"
: "${TILES:=16 32}"
: "${MODELS:=cuda sycl kokkos}"
: "${NCU_SET:=full}"
: "${NCU_CLOCK_CONTROL:=none}"
: "${BASELINE_WARMUP:=1}"
: "${BASELINE_RUNS:=3}"
: "${RESUME:=0}"

STAMP="$(date +%Y%m%d-%H%M%S)"
: "${OUTDIR:=$REPO_DIR/results/profiling/raw-runs/ncu-a30-$STAMP}"
mkdir -p "$OUTDIR"

exec > >(tee -a "$OUTDIR/profile.log") 2>&1

module use /usr/local.nfs/sgs/modulefiles 2>/dev/null || true
module load cuda/12.2.2 2>/dev/null || true

if ! command -v ncu >/dev/null 2>&1; then
    echo "ERROR: ncu is not available after loading cuda/12.2.2." >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi is unavailable; this is not a usable NVIDIA allocation." >&2
    exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
if [[ "$GPU_NAME" != *A30* ]] && [ "${ALLOW_NON_A30:-0}" != "1" ]; then
    echo "ERROR: Expected NVIDIA A30, found: $GPU_NAME" >&2
    exit 1
fi

{
    echo "timestamp=$(date --iso-8601=seconds)"
    echo "host=$MACHINE"
    echo "slurm_job_id=${SLURM_JOB_ID:-interactive}"
    echo "n=$N"
    echo "tiles=$TILES"
    echo "models=$MODELS"
    echo "ncu_set=$NCU_SET"
    echo "ncu_clock_control=$NCU_CLOCK_CONTROL"
    echo "experiment_commit=$(git -C "$REPO_DIR" rev-parse HEAD)"
    echo
    nvidia-smi --query-gpu=name,uuid,compute_cap,memory.total,driver_version,pstate,clocks.current.sm,clocks.current.memory,power.limit --format=csv
    echo
    ncu --version
    echo
    module list 2>&1 || true
} > "$OUTDIR/metadata.txt"

echo "Profiling $GPU_NAME on $MACHINE"
echo "Output: $OUTDIR"
echo "N=$N; tiles=$TILES; models=$MODELS; NCU set=$NCU_SET"
echo "Resume completed cases: $RESUME"

configure_model() {
    local model=$1
    RUN_ENV=(env)
    NCU_FILTER=()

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
            NCU_FILTER+=(--kernel-name-base demangled --kernel-name "regex:TiledFunctor")
            ;;
        *)
            echo "ERROR: Unknown model '$model'" >&2
            exit 1
            ;;
    esac

    if [ ! -x "$BIN" ]; then
        echo "ERROR: Missing executable $BIN" >&2
        echo "Run scripts/setup_simcl1.sh once on the cluster." >&2
        exit 1
    fi
}

for model in $MODELS; do
    configure_model "$model"
    for tile in $TILES; do
        prefix="$OUTDIR/ncu_${model}_B${tile}"
        baseline="${prefix}_baseline.txt"
        report="${prefix}.ncu-rep"
        csv="${prefix}.csv"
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

        echo "=== $model, B=$tile: Nsight Compute ($NCU_SET) ==="
        profile_complete=0
        if [ "$RESUME" = "1" ] && [ -s "$report" ] && [ -s "$csv" ]; then
            echo "Existing report and CSV retained"
            profile_complete=1
        elif [ "$RESUME" = "1" ] && [ -s "$report" ]; then
            echo "Existing report found; regenerating CSV"
            csv_tmp="${csv}.tmp"
            if ncu --import "$report" --page raw --csv > "$csv_tmp"; then
                mv "$csv_tmp" "$csv"
                profile_complete=1
            else
                rm -f "$csv_tmp"
                echo "Existing report is not importable; profiling again"
            fi
        fi

        if [ "$profile_complete" = "0" ]; then
            if ! ncu \
                --set "$NCU_SET" \
                --clock-control "$NCU_CLOCK_CONTROL" \
                --target-processes all \
                --replay-mode kernel \
                --launch-count 1 \
                --force-overwrite \
                "${NCU_FILTER[@]}" \
                --export "$prefix" \
                "${RUN_ENV[@]}" "$BIN" "$N" "$N" "$N" 0 1 "$tile"; then
                echo "ERROR: Nsight Compute failed for $model B=$tile." >&2
                echo "If the log contains ERR_NVGPUCTRPERM, performance counters are disabled for non-admin users; ask the cluster administrator to permit profiling." >&2
                exit 1
            fi

            if [ ! -s "$report" ]; then
                echo "ERROR: No report was produced. The kernel filter may not match this build." >&2
                echo "Inspect kernel names with: ncu --set basic --export inventory ${RUN_ENV[*]} $BIN $N $N $N 0 1 $tile" >&2
                exit 1
            fi

            csv_tmp="${csv}.tmp"
            if ! ncu --import "$report" --page raw --csv > "$csv_tmp"; then
                rm -f "$csv_tmp"
                echo "ERROR: Could not import $report" >&2
                exit 1
            fi
            mv "$csv_tmp" "$csv"
        fi

        if ! head -n 1 "$csv" | grep -q '"gpu__time_duration.sum"'; then
            echo "ERROR: Raw CSV validation failed for $model B=$tile" >&2
            exit 1
        fi
    done
done

python3 "$SCRIPT_DIR/summarize_ncu.py" "$OUTDIR"

echo
echo "Completed A30 profile set: $OUTDIR"
echo "Open any report with: ncu-ui <file>.ncu-rep"
