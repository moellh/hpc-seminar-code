#!/usr/bin/env bash

# Run all benchmark configurations for the current machine.
# Appends to results/measurements.csv
#
# Environment overrides:
#   WARMUP is number of warmup iterations
#   INNER is number of inner iterations
#   SIZES is space separated list of matrix sizes
#   TILES is space separated list of tile sizes
#
# Usage:
#   # Quick test:
#   SIZES="1024" TILES="16" bash scripts/run_all.sh
#
#   # Full run with defaults:
#   bash scripts/run_all.sh  # Full run with defaults

set -euo pipefail
export LC_NUMERIC=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Default parameters
: "${WARMUP:=3}"
: "${INNER:=10}"
: "${SIZES:=1024 2048 4096 8192 16384}"
: "${TILES:=8 12 16 24 32}"

# Programming models for this machine
MACHINE=$(hostname -s)
case "$MACHINE" in
    simcl1n1|simcl1n2) MODELS="cuda kokkos sycl" ;;
    simcl1n3)        MODELS="kokkos sycl" ;;
    d3-g2-c1-xlarge-us-e1|intel-server) MODELS="kokkos sycl" ;;
    *) echo "Unknown machine: $MACHINE" >&2; exit 1 ;;
esac

echo "run_all.sh on $MACHINE with:"
echo "  Models: $MODELS"
echo "  Sizes:  $SIZES"
echo "  Tiles:  $TILES"
echo ""

TOTAL=0
OK=0
FAIL=0

for size in $SIZES; do
    for model in $MODELS; do
        for tile in $TILES; do
            TOTAL=$((TOTAL + 1))
            echo -n "  $model sz=$size tile=$tile w=$WARMUP i=$INNER ... "
            if bash "$SCRIPT_DIR/run_one.sh" "$model" "$size" "$tile" "$WARMUP" "$INNER"; then
                OK=$((OK + 1))
            else
                echo "FAIL"
                FAIL=$((FAIL + 1))
            fi
        done
    done
done

echo ""
echo "Done with $OK/$TOTAL OK and $FAIL failed"
