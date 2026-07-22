#!/usr/bin/env python3
"""
Aggregate multi-size A30 Nsight results into analysis-ready CSV files.

Example:

    python3 scripts/aggregate_a30_matrix.py \
        --ncu 4096=results/profiling/ncu-n4096 \
        --nsys 4096=results/profiling/nsys-n4096 \
        --output-dir results/profiling/a30-aggregate

Mappings may be repeated, including multiple directories for one matrix size
when those directories contain disjoint tile or model subsets.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


MODELS = ("cuda", "sycl", "kokkos")
MODEL_ORDER = {model: index for index, model in enumerate(MODELS)}
NSYS_KERNEL_RE = re.compile(
    r"^nsys_(cuda|sycl|kokkos)_B(\d+)_cuda_gpu_kern_sum\.csv$"
)
NUMBER_RE = re.compile(
    r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?$"
)
GEMM_PATTERNS = {
    "cuda": ("matmul_tiled",),
    "sycl": ("bench_tiled", "matmul_tiled"),
    "kokkos": ("tiledfunctor",),
}
INITIALIZATION_KERNEL_PATTERNS = {
    "cuda": ("initialize", "initialise", "init_", "fill", "zero"),
    "sycl": ("initialize", "initialise", "init_", "fill", "zero"),
    "kokkos": (
        "parallelfor<main::[lambda(int)",
        "init_lock_arrays",
        "query_cuda_kernel_arch",
        "initialize",
        "initialise",
        "fill",
        "zero",
    ),
}
PROVENANCE_FIELDS = (
    "profile_timestamp",
    "profile_host",
    "slurm_job_id",
    "experiment_commit",
    "source_dir",
    "metadata_source",
)
BASELINE_FIELDS = (
    "baseline_time_ms",
    "baseline_time_std_ms",
    "baseline_gflops",
    "baseline_gflops_std",
)
NSYS_SUFFIXES = {
    "kernel": "cuda_gpu_kern_sum",
    "api": "cuda_api_sum",
    "memory_time": "cuda_gpu_mem_time_sum",
    "memory_size": "cuda_gpu_mem_size_sum",
    "os_runtime": "osrt_sum",
}


class AggregationError(ValueError):
    """Raised when a profiling directory is incomplete or inconsistent."""


def parse_number(value: str) -> float:
    """Parse Nsight numbers with decimal points or locale decimal commas."""
    text = value.strip().replace("\u00a0", "").replace("\u202f", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text:
        raise ValueError("empty number")

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    return float(text)


def normalized_number(value: str) -> str | float:
    """Return a numeric CSV value when the complete field is numeric."""
    text = value.strip()
    if not text or not NUMBER_RE.match(text):
        return value
    try:
        return parse_number(text)
    except ValueError:
        return value


def parse_mapping(value: str) -> tuple[int, Path]:
    """Parse an N=DIR command-line mapping."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected N=DIR, got {value!r}")
    size_text, directory_text = value.split("=", 1)
    try:
        size = int(size_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"matrix size must be an integer in {value!r}"
        ) from exc
    if size <= 0 or not directory_text:
        raise argparse.ArgumentTypeError(f"expected positive N and DIR in {value!r}")
    return size, Path(directory_text).expanduser()


def read_metadata(directory: Path, expected_n: int) -> tuple[dict[str, str], Path]:
    """Read the key-value preamble from metadata.txt and validate N."""
    path = directory / "metadata.txt"
    if not path.is_file():
        raise AggregationError(f"missing metadata: {path}")

    metadata: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.-]*$", key):
            metadata[key] = value.strip()

    if "n" not in metadata:
        raise AggregationError(f"metadata has no n= entry: {path}")
    try:
        metadata_n = int(metadata["n"])
    except ValueError as exc:
        raise AggregationError(f"invalid metadata n={metadata['n']!r}: {path}") from exc
    if metadata_n != expected_n:
        raise AggregationError(
            f"mapping N={expected_n} disagrees with metadata n={metadata_n}: {path}"
        )
    return metadata, path.resolve()


def provenance(
    directory: Path,
    metadata: dict[str, str],
    metadata_path: Path,
) -> dict[str, str]:
    """Select stable provenance fields shared by all output tables."""
    return {
        "profile_timestamp": metadata.get("timestamp", ""),
        "profile_host": metadata.get("host", ""),
        "slurm_job_id": metadata.get("slurm_job_id", ""),
        "experiment_commit": metadata.get("experiment_commit", ""),
        "source_dir": portable_path(directory),
        "metadata_source": portable_path(metadata_path),
    }


def portable_path(path: Path) -> str:
    """Use repository-relative provenance paths when the input is in-tree."""
    resolved = path.resolve()
    repository = Path(__file__).resolve().parents[1]
    try:
        return str(resolved.relative_to(repository))
    except ValueError:
        return str(resolved)


def read_baseline(path: Path, expected_tile: int) -> dict[str, float]:
    """Read one benchmark baseline row and validate its tile."""
    if not path.is_file():
        raise AggregationError(f"missing baseline: {path}")

    for line in reversed(
        path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        fields = line.split()
        if len(fields) < 5 or not fields[0].startswith("TILE="):
            continue
        try:
            tile = int(fields[0].split("=", 1)[1])
        except ValueError:
            continue
        if tile != expected_tile:
            continue
        try:
            values = [parse_number(value) for value in fields[1:5]]
        except ValueError as exc:
            raise AggregationError(f"invalid baseline row in {path}: {line}") from exc
        return dict(zip(BASELINE_FIELDS, values))

    raise AggregationError(
        f"no TILE={expected_tile} result row found in baseline: {path}"
    )


def read_dict_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a regular CSV with a header on its first line."""
    if not path.is_file():
        raise AggregationError(f"missing CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise AggregationError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def read_nsys_report(
    path: Path,
    required_columns: set[str],
) -> list[dict[str, str]]:
    """Read an nsys stats CSV while skipping its diagnostic preamble."""
    if not path.is_file():
        raise AggregationError(f"missing Nsight Systems report: {path}")
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        raw_rows = list(csv.reader(handle))

    header_index = next(
        (
            index
            for index, row in enumerate(raw_rows)
            if required_columns.issubset(set(row))
        ),
        None,
    )
    if header_index is None:
        columns = ", ".join(sorted(required_columns))
        raise AggregationError(f"report lacks columns {columns}: {path}")

    header = raw_rows[header_index]
    records = [
        dict(zip(header, row))
        for row in raw_rows[header_index + 1 :]
        if len(row) == len(header)
    ]
    if not records:
        raise AggregationError(f"report has a header but no data rows: {path}")
    return records


def numeric(row: dict[str, str], column: str) -> float:
    """Read a numeric report field, treating an empty field as zero."""
    value = row.get(column, "").strip()
    return parse_number(value) if value else 0.0


def sum_metric(
    rows: Iterable[dict[str, str]],
    column: str,
    predicate: Callable[[dict[str, str]], bool],
) -> float:
    """Sum one numeric column over matching report rows."""
    return sum(numeric(row, column) for row in rows if predicate(row))


def row_calls(row: dict[str, str]) -> float:
    """Read the call or instance count used by a report version."""
    for column in ("Num Calls", "Calls", "Count", "Instances"):
        if row.get(column, "").strip():
            return numeric(row, column)
    return 0.0


def select_gemm_kernel(
    model: str,
    rows: Sequence[dict[str, str]],
) -> tuple[dict[str, str] | None, str]:
    """Select the benchmark GEMM by model-specific symbols when available."""
    patterns = GEMM_PATTERNS.get(model, ())
    for pattern in patterns:
        candidates = [
            row for row in rows if pattern in row.get("Name", "").lower()
        ]
        if candidates:
            return (
                max(candidates, key=lambda row: numeric(row, "Total Time (ns)")),
                f"model_pattern:{pattern}",
            )
    if rows:
        return (
            max(rows, key=lambda row: numeric(row, "Total Time (ns)")),
            "fallback_largest",
        )
    return None, "no_kernel_rows"


def is_initialization_kernel(model: str, name: str) -> bool:
    """Classify known benchmark or runtime initialization kernels."""
    lower_name = name.lower()
    return any(
        pattern in lower_name
        for pattern in INITIALIZATION_KERNEL_PATTERNS.get(model, ())
    )


def memory_total_mb(row: dict[str, str]) -> float:
    """Normalize an nsys memory-size total to decimal megabytes."""
    total_column = next(
        (column for column in row if column.startswith("Total (")),
        None,
    )
    if total_column is None:
        return 0.0
    value = numeric(row, total_column)
    unit = total_column[7:-1].strip().lower()
    factors = {
        "b": 1e-6,
        "kb": 1e-3,
        "kib": 1024 / 1e6,
        "mb": 1.0,
        "mib": 1024**2 / 1e6,
        "gb": 1e3,
        "gib": 1024**3 / 1e6,
    }
    return value * factors.get(unit, 1.0)


def case_sort_key(row: dict[str, object]) -> tuple[int, int, int]:
    """Sort output by N, CUDA/SYCL/Kokkos, then tile."""
    return (
        int(row["N"]),
        MODEL_ORDER.get(str(row["model"]), len(MODEL_ORDER)),
        int(row["tile"]),
    )


def aggregate_ncu(
    mappings: Sequence[tuple[int, Path]],
) -> tuple[list[dict[str, object]], list[str], list[dict[str, object]]]:
    """Aggregate ncu_key_metrics.csv and adjacent unprofiled baselines."""
    output: list[dict[str, object]] = []
    metric_fields: list[str] = []
    sources: list[dict[str, object]] = []
    seen_cases: set[tuple[int, str, int]] = set()

    for size, unresolved_directory in mappings:
        directory = unresolved_directory.resolve()
        if not directory.is_dir():
            raise AggregationError(f"not a directory: {directory}")
        metadata, metadata_path = read_metadata(directory, size)
        common_provenance = provenance(directory, metadata, metadata_path)
        metrics_path = directory / "ncu_key_metrics.csv"
        rows, fields = read_dict_csv(metrics_path)
        required = {"model", "tile", "kernel"}
        if not required.issubset(fields):
            raise AggregationError(
                f"ncu_key_metrics.csv lacks model, tile, or kernel: {metrics_path}"
            )
        for field in fields:
            if field not in ("model", "tile") and field not in metric_fields:
                metric_fields.append(field)

        directory_cases = 0
        for raw in rows:
            model = raw.get("model", "").strip().lower()
            try:
                tile = int(raw.get("tile", ""))
            except ValueError as exc:
                raise AggregationError(f"invalid tile in {metrics_path}: {raw}") from exc
            if model not in MODELS:
                raise AggregationError(f"unknown model {model!r} in {metrics_path}")
            key = (size, model, tile)
            if key in seen_cases:
                raise AggregationError(
                    f"duplicate Nsight Compute case N={size}, model={model}, tile={tile}"
                )
            seen_cases.add(key)

            baseline_path = directory / f"ncu_{model}_B{tile}_baseline.txt"
            row: dict[str, object] = {
                "N": size,
                "model": model,
                "tile": tile,
            }
            row.update(read_baseline(baseline_path, tile))
            row.update(common_provenance)
            row["metrics_source"] = portable_path(metrics_path)
            row["baseline_source"] = portable_path(baseline_path)
            for field in fields:
                if field in ("model", "tile"):
                    continue
                value = raw.get(field, "")
                row[field] = value if field.endswith("_unit") or field == "kernel" else normalized_number(value)
            output.append(row)
            directory_cases += 1

        sources.append(
            {
                "tool": "ncu",
                "N": size,
                **common_provenance,
                "case_count": directory_cases,
                "primary_metrics_source": portable_path(metrics_path),
            }
        )

    return sorted(output, key=case_sort_key), metric_fields, sources


def nsys_case_paths(directory: Path, model: str, tile: int) -> dict[str, Path]:
    """Return all five nsys stats paths for one model and tile."""
    prefix = f"nsys_{model}_B{tile}"
    return {
        label: directory / f"{prefix}_{suffix}.csv"
        for label, suffix in NSYS_SUFFIXES.items()
    }


def aggregate_nsys(
    mappings: Sequence[tuple[int, Path]],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Aggregate all five Nsight Systems stats reports and baselines."""
    summaries: list[dict[str, object]] = []
    kernel_details: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    seen_cases: set[tuple[int, str, int]] = set()

    for size, unresolved_directory in mappings:
        directory = unresolved_directory.resolve()
        if not directory.is_dir():
            raise AggregationError(f"not a directory: {directory}")
        metadata, metadata_path = read_metadata(directory, size)
        common_provenance = provenance(directory, metadata, metadata_path)
        kernel_paths = sorted(directory.glob("nsys_*_B*_cuda_gpu_kern_sum.csv"))
        directory_cases = 0

        for kernel_path in kernel_paths:
            match = NSYS_KERNEL_RE.match(kernel_path.name)
            if not match:
                continue
            model, tile_text = match.groups()
            tile = int(tile_text)
            key = (size, model, tile)
            if key in seen_cases:
                raise AggregationError(
                    f"duplicate Nsight Systems case N={size}, model={model}, tile={tile}"
                )
            seen_cases.add(key)

            paths = nsys_case_paths(directory, model, tile)
            kernel_rows = read_nsys_report(
                paths["kernel"],
                {"Total Time (ns)", "Name"},
            )
            api_rows = read_nsys_report(
                paths["api"],
                {"Total Time (ns)", "Name"},
            )
            memory_time_rows = read_nsys_report(
                paths["memory_time"],
                {"Total Time (ns)", "Operation"},
            )
            memory_size_rows = read_nsys_report(
                paths["memory_size"],
                {"Operation"},
            )
            os_runtime_rows = read_nsys_report(
                paths["os_runtime"],
                {"Total Time (ns)", "Name"},
            )

            gemm, selection = select_gemm_kernel(model, kernel_rows)
            if gemm is None:
                raise AggregationError(f"kernel report has no data rows: {paths['kernel']}")
            if selection == "fallback_largest":
                print(
                    "WARNING: no model-specific GEMM symbol for "
                    f"N={size}, model={model}, tile={tile}; "
                    f"using largest kernel from {paths['kernel']}",
                    file=sys.stderr,
                )
            gemm_name = gemm.get("Name", "") if gemm else ""
            gemm_ns = numeric(gemm, "Total Time (ns)") if gemm else 0.0
            gemm_instances = row_calls(gemm) if gemm else 0.0
            all_kernel_ns = sum_metric(
                kernel_rows,
                "Total Time (ns)",
                lambda row: True,
            )
            initialization_kernel_ns = sum_metric(
                kernel_rows,
                "Total Time (ns)",
                lambda row: row is not gemm
                and is_initialization_kernel(model, row.get("Name", "")),
            )

            for kernel_row in kernel_rows:
                name = kernel_row.get("Name", "")
                role = "gemm" if kernel_row is gemm else "other"
                if kernel_row is not gemm and is_initialization_kernel(model, name):
                    role = "initialization"
                kernel_details.append(
                    {
                        "N": size,
                        "model": model,
                        "tile": tile,
                        "kernel_role": role,
                        "kernel": name,
                        "instances": row_calls(kernel_row),
                        "total_time_ms": numeric(kernel_row, "Total Time (ns)") / 1e6,
                        **common_provenance,
                        "kernel_stats_source": portable_path(paths["kernel"]),
                    }
                )

            api_name = lambda row: row.get("Name", "").lower()
            is_sync = lambda row: "synchronize" in api_name(row)
            is_launch = lambda row: (
                "launch" in api_name(row) and "kernel" in api_name(row)
            )
            is_memcpy_api = lambda row: "memcpy" in api_name(row)
            is_memset_api = lambda row: "memset" in api_name(row)
            is_alloc_api = lambda row: (
                "malloc" in api_name(row) or "hostalloc" in api_name(row)
            )
            is_free_api = lambda row: "free" in api_name(row)

            operation = lambda row: row.get("Operation", "").lower()
            is_transfer = lambda row: "memcpy" in operation(row)
            is_h2d = lambda row: (
                "memcpy" in operation(row)
                and any(token in operation(row) for token in ("htod", "h2d"))
            )
            is_d2h = lambda row: (
                "memcpy" in operation(row)
                and any(token in operation(row) for token in ("dtoh", "d2h"))
            )
            is_memory_init = lambda row: "memset" in operation(row)

            baseline_path = directory / f"nsys_{model}_B{tile}_baseline.txt"
            row: dict[str, object] = {
                "N": size,
                "model": model,
                "tile": tile,
            }
            row.update(read_baseline(baseline_path, tile))
            row.update(
                {
                    "gemm_kernel": gemm_name,
                    "gemm_kernel_selection": selection,
                    "gemm_kernel_ms": gemm_ns / 1e6,
                    "gemm_kernel_instances": gemm_instances,
                    "all_kernel_ms": all_kernel_ns / 1e6,
                    "auxiliary_kernel_ms": (all_kernel_ns - gemm_ns) / 1e6,
                    "initialization_kernel_ms": initialization_kernel_ns / 1e6,
                    "launch_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_launch
                    )
                    / 1e6,
                    "launch_api_calls": sum(
                        row_calls(api_row) for api_row in api_rows if is_launch(api_row)
                    ),
                    "synchronization_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_sync
                    )
                    / 1e6,
                    "synchronization_api_calls": sum(
                        row_calls(api_row) for api_row in api_rows if is_sync(api_row)
                    ),
                    "memory_transfer_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_memcpy_api
                    )
                    / 1e6,
                    "memory_transfer_api_calls": sum(
                        row_calls(api_row)
                        for api_row in api_rows
                        if is_memcpy_api(api_row)
                    ),
                    "memory_init_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_memset_api
                    )
                    / 1e6,
                    "memory_init_api_calls": sum(
                        row_calls(api_row)
                        for api_row in api_rows
                        if is_memset_api(api_row)
                    ),
                    "allocation_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_alloc_api
                    )
                    / 1e6,
                    "allocation_api_calls": sum(
                        row_calls(api_row)
                        for api_row in api_rows
                        if is_alloc_api(api_row)
                    ),
                    "free_api_ms": sum_metric(
                        api_rows, "Total Time (ns)", is_free_api
                    )
                    / 1e6,
                    "free_api_calls": sum(
                        row_calls(api_row)
                        for api_row in api_rows
                        if is_free_api(api_row)
                    ),
                    "memory_transfer_gpu_ms": sum_metric(
                        memory_time_rows, "Total Time (ns)", is_transfer
                    )
                    / 1e6,
                    "memory_transfer_mb": sum(
                        memory_total_mb(memory_row)
                        for memory_row in memory_size_rows
                        if is_transfer(memory_row)
                    ),
                    "memory_transfer_count": sum(
                        row_calls(memory_row)
                        for memory_row in memory_time_rows
                        if is_transfer(memory_row)
                    ),
                    "memory_h2d_gpu_ms": sum_metric(
                        memory_time_rows, "Total Time (ns)", is_h2d
                    )
                    / 1e6,
                    "memory_h2d_mb": sum(
                        memory_total_mb(memory_row)
                        for memory_row in memory_size_rows
                        if is_h2d(memory_row)
                    ),
                    "memory_d2h_gpu_ms": sum_metric(
                        memory_time_rows, "Total Time (ns)", is_d2h
                    )
                    / 1e6,
                    "memory_d2h_mb": sum(
                        memory_total_mb(memory_row)
                        for memory_row in memory_size_rows
                        if is_d2h(memory_row)
                    ),
                    "memory_init_gpu_ms": sum_metric(
                        memory_time_rows, "Total Time (ns)", is_memory_init
                    )
                    / 1e6,
                    "memory_init_mb": sum(
                        memory_total_mb(memory_row)
                        for memory_row in memory_size_rows
                        if is_memory_init(memory_row)
                    ),
                    "memory_init_count": sum(
                        row_calls(memory_row)
                        for memory_row in memory_time_rows
                        if is_memory_init(memory_row)
                    ),
                }
            )

            os_runtime_ns = sum_metric(
                os_runtime_rows,
                "Total Time (ns)",
                lambda os_row: True,
            )
            os_runtime_calls = sum(row_calls(os_row) for os_row in os_runtime_rows)
            top_os_runtime = (
                max(
                    os_runtime_rows,
                    key=lambda os_row: numeric(os_row, "Total Time (ns)"),
                )
                if os_runtime_rows
                else None
            )
            row.update(
                {
                    "os_runtime_ms": os_runtime_ns / 1e6,
                    "os_runtime_calls": os_runtime_calls,
                    "top_os_runtime": (
                        top_os_runtime.get("Name", "") if top_os_runtime else ""
                    ),
                    "top_os_runtime_ms": (
                        numeric(top_os_runtime, "Total Time (ns)") / 1e6
                        if top_os_runtime
                        else 0.0
                    ),
                    **common_provenance,
                    "baseline_source": portable_path(baseline_path),
                    "kernel_stats_source": portable_path(paths["kernel"]),
                    "api_stats_source": portable_path(paths["api"]),
                    "memory_time_stats_source": portable_path(paths["memory_time"]),
                    "memory_size_stats_source": portable_path(paths["memory_size"]),
                    "os_runtime_stats_source": portable_path(paths["os_runtime"]),
                }
            )
            summaries.append(row)
            directory_cases += 1

        if directory_cases == 0:
            raise AggregationError(
                f"no nsys_*_B*_cuda_gpu_kern_sum.csv reports in {directory}"
            )
        sources.append(
            {
                "tool": "nsys",
                "N": size,
                **common_provenance,
                "case_count": directory_cases,
                "primary_metrics_source": "five per-case nsys stats CSVs",
            }
        )

    return (
        sorted(summaries, key=case_sort_key),
        sorted(kernel_details, key=case_sort_key),
        sources,
    )


def ordered_fields(
    rows: Sequence[dict[str, object]],
    preferred: Sequence[str],
) -> list[str]:
    """Build a deterministic field order while retaining schema extensions."""
    fields: list[str] = []
    for field in preferred:
        if any(field in row for row in rows) and field not in fields:
            fields.append(field)
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    return fields


def write_rows(
    path: Path,
    rows: Sequence[dict[str, object]],
    preferred_fields: Sequence[str],
) -> None:
    """Write one aggregate table with a deterministic schema."""
    if not rows:
        return
    fields = ordered_fields(rows, preferred_fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    default_output = Path(__file__).resolve().parents[1] / "results/profiling"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ncu",
        action="append",
        default=[],
        type=parse_mapping,
        metavar="N=DIR",
        help="Nsight Compute directory for one matrix size, repeatable",
    )
    parser.add_argument(
        "--nsys",
        action="append",
        default=[],
        type=parse_mapping,
        metavar="N=DIR",
        help="Nsight Systems directory for one matrix size, repeatable",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"aggregate output directory, default: {default_output}",
    )
    parser.add_argument(
        "--prefix",
        default="a30",
        help="output filename prefix, default: a30",
    )
    args = parser.parse_args(argv)
    if not args.ncu and not args.nsys:
        parser.error("at least one --ncu or --nsys N=DIR mapping is required")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Aggregate requested input directories and print generated paths."""
    args = parse_args(argv)
    try:
        ncu_rows, ncu_metric_fields, ncu_sources = aggregate_ncu(args.ncu)
        nsys_rows, kernel_rows, nsys_sources = aggregate_nsys(args.nsys)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if ncu_rows:
        path = output_dir / f"{args.prefix}_ncu_matrix.csv"
        write_rows(
            path,
            ncu_rows,
            (
                "N",
                "model",
                "tile",
                *BASELINE_FIELDS,
                "kernel",
                *ncu_metric_fields,
                *PROVENANCE_FIELDS,
                "metrics_source",
                "baseline_source",
            ),
        )
        written.append(path)

    if nsys_rows:
        path = output_dir / f"{args.prefix}_nsys_matrix.csv"
        write_rows(
            path,
            nsys_rows,
            (
                "N",
                "model",
                "tile",
                *BASELINE_FIELDS,
                "gemm_kernel",
                "gemm_kernel_selection",
                "gemm_kernel_ms",
                "gemm_kernel_instances",
                "all_kernel_ms",
                "auxiliary_kernel_ms",
                "initialization_kernel_ms",
                "launch_api_ms",
                "launch_api_calls",
                "synchronization_api_ms",
                "synchronization_api_calls",
                "memory_transfer_api_ms",
                "memory_transfer_api_calls",
                "memory_init_api_ms",
                "memory_init_api_calls",
                "allocation_api_ms",
                "allocation_api_calls",
                "free_api_ms",
                "free_api_calls",
                "memory_transfer_gpu_ms",
                "memory_transfer_mb",
                "memory_transfer_count",
                "memory_h2d_gpu_ms",
                "memory_h2d_mb",
                "memory_d2h_gpu_ms",
                "memory_d2h_mb",
                "memory_init_gpu_ms",
                "memory_init_mb",
                "memory_init_count",
                "os_runtime_ms",
                "os_runtime_calls",
                "top_os_runtime",
                "top_os_runtime_ms",
                *PROVENANCE_FIELDS,
                "baseline_source",
                "kernel_stats_source",
                "api_stats_source",
                "memory_time_stats_source",
                "memory_size_stats_source",
                "os_runtime_stats_source",
            ),
        )
        written.append(path)

        path = output_dir / f"{args.prefix}_nsys_kernels.csv"
        write_rows(
            path,
            kernel_rows,
            (
                "N",
                "model",
                "tile",
                "kernel_role",
                "kernel",
                "instances",
                "total_time_ms",
                *PROVENANCE_FIELDS,
                "kernel_stats_source",
            ),
        )
        written.append(path)

    source_rows = ncu_sources + nsys_sources
    if source_rows:
        path = output_dir / f"{args.prefix}_provenance.csv"
        write_rows(
            path,
            source_rows,
            (
                "tool",
                "N",
                *PROVENANCE_FIELDS,
                "case_count",
                "primary_metrics_source",
            ),
        )
        written.append(path)

    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
