#!/usr/bin/env python3
"""
Combine Nsight Compute raw-page CSV exports into tables.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


KEY_METRICS = {
    "duration": ("gpu__time_duration.sum",),
    "registers_per_thread": ("launch__registers_per_thread",),
    "shared_mem_per_block": ("launch__shared_mem_per_block",),
    "dynamic_shared_mem_per_block": ("launch__shared_mem_per_block_dynamic",),
    "static_shared_mem_per_block": ("launch__shared_mem_per_block_static",),
    "shared_mem_config_size": ("launch__shared_mem_config_size",),
    "threads_per_block": ("launch__block_size",),
    "register_block_limit": ("launch__occupancy_limit_registers",),
    "shared_mem_block_limit": ("launch__occupancy_limit_shared_mem",),
    "achieved_occupancy": ("sm__warps_active.avg.pct_of_peak_sustained_active",),
    "sm_throughput": ("sm__throughput.avg.pct_of_peak_sustained_elapsed",),
    "fp64_pipe_active": (
        "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed",
    ),
    "dfma_per_cycle": (
        "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum.per_cycle_elapsed",
    ),
    "dram_throughput": (
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    ),
    "l2_throughput": ("lts__throughput.avg.pct_of_peak_sustained_elapsed",),
    "l2_hit_rate": ("lts__t_sector_hit_rate.pct",),
    "dram_read_bytes": ("dram__bytes_read.sum",),
    "dram_write_bytes": ("dram__bytes_write.sum",),
    "barrier_stall": (
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    ),
    "long_scoreboard_stall": (
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    ),
}

NAME_RE = re.compile(r"ncu_(cuda|sycl|kokkos)_B(\d+)\.csv$")


def raw_rows(path: Path) -> list[dict[str, str]]:
    """Read row-oriented or wide raw CSV emitted by supported Nsight versions."""
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        rows = list(csv.reader(handle))

    long_header_index = None
    for index, row in enumerate(rows):
        if "Metric Name" in row and "Metric Value" in row:
            long_header_index = index
            break
    if long_header_index is not None:
        header = rows[long_header_index]
        output: list[dict[str, str]] = []
        for row in rows[long_header_index + 1 :]:
            if len(row) != len(header):
                continue
            record = dict(zip(header, row))
            if record.get("Metric Name"):
                output.append(record)
        return output

    wide_header_index = None
    for index, row in enumerate(rows):
        if "Kernel Name" in row and "gpu__time_duration.sum" in row:
            wide_header_index = index
            break
    if wide_header_index is None or wide_header_index + 2 >= len(rows):
        raise ValueError("no supported raw metric header found")

    header = rows[wide_header_index]
    units = rows[wide_header_index + 1]
    kernel_index = header.index("Kernel Name")
    output = []
    for values in rows[wide_header_index + 2 :]:
        if len(values) != len(header) or not values[kernel_index]:
            continue
        kernel = values[kernel_index]
        for column, metric in enumerate(header):
            if "__" not in metric:
                continue
            output.append(
                {
                    "Kernel Name": kernel,
                    "Section Name": "",
                    "Metric Name": metric,
                    "Metric Unit": units[column] if column < len(units) else "",
                    "Metric Value": values[column],
                }
            )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="A profile_a30.sh output directory")
    args = parser.parse_args()
    directory = args.directory.resolve()

    all_metrics: list[dict[str, str]] = []
    wide_rows: list[dict[str, str]] = []
    failures: list[str] = []

    for path in sorted(directory.glob("ncu_*_B*.csv")):
        match = NAME_RE.match(path.name)
        if not match:
            continue
        model, tile = match.groups()
        try:
            rows = raw_rows(path)
        except ValueError as exc:
            failures.append(f"{path.name}: {exc}")
            continue

        kernel = next((row.get("Kernel Name", "") for row in rows if row.get("Kernel Name")), "")
        values: dict[str, tuple[str, str]] = {}
        for row in rows:
            metric = row.get("Metric Name", "")
            unit = row.get("Metric Unit", "")
            value = row.get("Metric Value", "")
            values.setdefault(metric, (value, unit))
            all_metrics.append(
                {
                    "model": model,
                    "tile": tile,
                    "kernel": row.get("Kernel Name", kernel),
                    "section": row.get("Section Name", ""),
                    "metric": metric,
                    "unit": unit,
                    "value": value,
                    "source": path.name,
                }
            )

        wide: dict[str, str] = {"model": model, "tile": tile, "kernel": kernel}
        for label, metrics in KEY_METRICS.items():
            value, unit = next(
                (values[metric] for metric in metrics if metric in values),
                ("", ""),
            )
            wide[label] = value
            wide[f"{label}_unit"] = unit
        wide_rows.append(wide)

    if not wide_rows:
        for failure in failures:
            print(f"WARNING: {failure}", file=sys.stderr)
        print(f"ERROR: no usable ncu_*_B*.csv files in {directory}", file=sys.stderr)
        return 1

    long_path = directory / "ncu_metrics_long.csv"
    with long_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "tile", "kernel", "section", "metric", "unit", "value", "source"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_metrics)

    wide_path = directory / "ncu_key_metrics.csv"
    with wide_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "tile", "kernel"]
        for label in KEY_METRICS:
            fieldnames.extend([label, f"{label}_unit"])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(wide_rows, key=lambda row: (row["model"], int(row["tile"]))))

    for failure in failures:
        print(f"WARNING: {failure}", file=sys.stderr)
    print(long_path)
    print(wide_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
