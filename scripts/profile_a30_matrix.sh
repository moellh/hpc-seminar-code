#!/usr/bin/env bash

# Resume-safe exhaustive A30 profiling matrix.
#
# Covers every configuration declared by this experiment:
#   models: CUDA, AdaptiveCpp, Kokkos
#   square matrix sizes: 1024, 2048, 4096, 8192, 16384
#   square tile sizes: 8, 12, 16, 24, 32
#   profilers: Nsight Systems and Nsight Compute full

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${SIZES:=16384 8192 4096 2048 1024}"
: "${TILES:=8 12 16 24 32}"
: "${MODELS:=cuda sycl kokkos}"
: "${PROFILE_TOOLS:=nsys ncu}"
: "${NCU_SET:=full}"
: "${RESUME:=1}"
: "${BASELINE_WARMUP:=1}"
: "${BASELINE_RUNS:=3}"

STAMP="$(date +%Y%m%d-%H%M%S)"
: "${OUTROOT:=$REPO_DIR/results/profiling/raw-runs/a30-matrix-$STAMP}"
mkdir -p "$OUTROOT"

exec > >(tee -a "$OUTROOT/matrix.log") 2>&1

case " $PROFILE_TOOLS " in
    *" ncu "*) ;;
    *" nsys "*) ;;
    *)
        echo "ERROR: PROFILE_TOOLS must contain ncu, nsys, or both" >&2
        exit 1
        ;;
esac

for tool in $PROFILE_TOOLS; do
    case "$tool" in
        ncu|nsys) ;;
        *)
            echo "ERROR: Unknown profiling tool $tool" >&2
            exit 1
            ;;
    esac
done

echo "A30 exhaustive profiling matrix"
echo "Sizes: $SIZES"
echo "Tiles: $TILES"
echo "Models: $MODELS"
echo "Tools: $PROFILE_TOOLS"
echo "Output root: $OUTROOT"
echo "Resume completed cases: $RESUME"

resolve_outdir() {
    local tool=$1
    local size=$2
    local variable
    local override

    if [ "$tool" = "ncu" ]; then
        variable="NCU_OUTDIR_${size}"
    else
        variable="NSYS_OUTDIR_${size}"
    fi
    override="${!variable:-}"

    if [ -n "$override" ]; then
        printf '%s\n' "$override"
    else
        printf '%s/%s-n%s\n' "$OUTROOT" "$tool" "$size"
    fi
}

for tool in $PROFILE_TOOLS; do
    for size in $SIZES; do
        outdir="$(resolve_outdir "$tool" "$size")"
        mkdir -p "$outdir"

        echo
        echo "=== $tool matrix, N=$size ==="
        echo "Output: $outdir"

        if [ "$tool" = "ncu" ]; then
            N="$size" \
            TILES="$TILES" \
            MODELS="$MODELS" \
            NCU_SET="$NCU_SET" \
            RESUME="$RESUME" \
            BASELINE_WARMUP="$BASELINE_WARMUP" \
            BASELINE_RUNS="$BASELINE_RUNS" \
            OUTDIR="$outdir" \
                bash "$SCRIPT_DIR/profile_a30.sh"
        else
            N="$size" \
            TILES="$TILES" \
            MODELS="$MODELS" \
            RESUME="$RESUME" \
            BASELINE_WARMUP="$BASELINE_WARMUP" \
            BASELINE_RUNS="$BASELINE_RUNS" \
            OUTDIR="$outdir" \
                bash "$SCRIPT_DIR/profile_nsys_a30.sh"
        fi

        touch "$outdir/.complete"
        printf '%s\t%s\t%s\t%s\n' \
            "$(date --iso-8601=seconds)" "$tool" "$size" "$outdir" \
            >> "$OUTROOT/completed.tsv"
    done
done

echo
echo "Completed exhaustive A30 profiling matrix"
echo "Output root: $OUTROOT"
