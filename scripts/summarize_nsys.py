#!/usr/bin/env python3
"""
Combine Nsight Systems CSV reports into compact kernel and runtime tables.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


NAME_RE = re.compile(r"nsys_(cuda|sycl|kokkos)_B(\d+)_cuda_gpu_kern_sum\.csv$")
BASELINE_RE = re.compile(
    r"^TILE=(?P<tile>\d+)\s+"
    r"(?P<time_ms>[0-9.]+)\s+"
    r"(?P<time_std_ms>[0-9.]+)\s+"
    r"(?P<gflops>[0-9.]+)\s+"
    r"(?P<gflops_std>[0-9.]+)$"
)


def report_rows(path: Path, first_column: str) -> list[dict[str, str]]:
    """Read an nsys stats CSV while skipping its diagnostic preamble."""
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        rows = list(csv.reader(handle))

    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0] == first_column),
        None,
    )
    if header_index is None:
        return []

    header = rows[header_index]
    return [
        dict(zip(header, row))
        for row in rows[header_index + 1 :]
        if len(row) == len(header)
    ]


def number(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


def baseline(path: Path) -> dict[str, str]:
    for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        match = BASELINE_RE.match(line.strip())
        if match:
            return match.groupdict()
    return {
        "tile": "",
        "time_ms": "",
        "time_std_ms": "",
        "gflops": "",
        "gflops_std": "",
    }


def operation_total(
    rows: list[dict[str, str]],
    value_column: str,
    predicate: callable,
) -> float:
    return sum(number(row.get(value_column, "0")) for row in rows if predicate(row))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="A profile_nsys_a30.sh output directory")
    args = parser.parse_args()
    directory = args.directory.resolve()

    summaries: list[dict[str, str | float]] = []
    kernel_rows: list[dict[str, str | float]] = []

    for kernel_path in sorted(directory.glob("nsys_*_B*_cuda_gpu_kern_sum.csv")):
        match = NAME_RE.match(kernel_path.name)
        if not match:
            continue
        model, tile = match.groups()
        prefix = directory / f"nsys_{model}_B{tile}"

        kernels = report_rows(kernel_path, "Time (%)")
        kernels.sort(key=lambda row: number(row.get("Total Time (ns)", "0")), reverse=True)
        total_kernel_ns = sum(number(row.get("Total Time (ns)", "0")) for row in kernels)
        main_kernel_ns = number(kernels[0].get("Total Time (ns)", "0")) if kernels else 0.0
        main_kernel = kernels[0].get("Name", "") if kernels else ""

        for row in kernels:
            kernel_rows.append(
                {
                    "model": model,
                    "tile": tile,
                    "kernel": row.get("Name", ""),
                    "instances": row.get("Instances", ""),
                    "total_time_ms": number(row.get("Total Time (ns)", "0")) / 1e6,
                }
            )

        api_rows = report_rows(prefix.with_name(prefix.name + "_cuda_api_sum.csv"), "Time (%)")
        mem_time_rows = report_rows(
            prefix.with_name(prefix.name + "_cuda_gpu_mem_time_sum.csv"),
            "Time (%)",
        )
        mem_size_rows = report_rows(
            prefix.with_name(prefix.name + "_cuda_gpu_mem_size_sum.csv"),
            "Total (MB)",
        )
        run = baseline(prefix.with_name(prefix.name + "_baseline.txt"))

        sync_ns = operation_total(
            api_rows,
            "Total Time (ns)",
            lambda row: "Synchronize" in row.get("Name", ""),
        )
        launch_ns = operation_total(
            api_rows,
            "Total Time (ns)",
            lambda row: "LaunchKernel" in row.get("Name", ""),
        )
        memcpy_api_ns = operation_total(
            api_rows,
            "Total Time (ns)",
            lambda row: row.get("Name", "").startswith("cudaMemcpy"),
        )

        transfer_ns = operation_total(
            mem_time_rows,
            "Total Time (ns)",
            lambda row: "memcpy" in row.get("Operation", ""),
        )
        memset_ns = operation_total(
            mem_time_rows,
            "Total Time (ns)",
            lambda row: "memset" in row.get("Operation", ""),
        )
        transfer_mb = operation_total(
            mem_size_rows,
            "Total (MB)",
            lambda row: "memcpy" in row.get("Operation", ""),
        )
        memset_mb = operation_total(
            mem_size_rows,
            "Total (MB)",
            lambda row: "memset" in row.get("Operation", ""),
        )

        summaries.append(
            {
                "model": model,
                "tile": tile,
                "baseline_time_ms": run["time_ms"],
                "baseline_time_std_ms": run["time_std_ms"],
                "baseline_gflops": run["gflops"],
                "baseline_gflops_std": run["gflops_std"],
                "main_kernel": main_kernel,
                "main_kernel_ms": main_kernel_ns / 1e6,
                "other_kernel_ms": (total_kernel_ns - main_kernel_ns) / 1e6,
                "sync_api_ms": sync_ns / 1e6,
                "launch_api_ms": launch_ns / 1e6,
                "memcpy_api_ms": memcpy_api_ns / 1e6,
                "gpu_transfer_ms": transfer_ns / 1e6,
                "gpu_memset_ms": memset_ns / 1e6,
                "gpu_transfer_mb": transfer_mb,
                "gpu_memset_mb": memset_mb,
            }
        )

    if not summaries:
        parser.error(f"no Nsight Systems CSV reports found in {directory}")

    summary_path = directory / "nsys_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(sorted(summaries, key=lambda row: (str(row["model"]), int(row["tile"]))))

    kernels_path = directory / "nsys_kernels.csv"
    with kernels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kernel_rows[0]))
        writer.writeheader()
        writer.writerows(kernel_rows)

    print(summary_path)
    print(kernels_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
