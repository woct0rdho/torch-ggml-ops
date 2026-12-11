"""Timing protocol, robust log-space statistics, stability diagnostics, and report I/O."""

import gc
import json
import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch

from tools.cases import Case

_AUTO_TARGET_WINDOW_MS = 2.0
_AUTO_LAUNCHES_MAX = 20
_CACHE_FLUSH_BYTES = 64 * 1024 * 1024  # 2x Strix Halo 32 MiB MALL
_CACHE_FLUSH_ROWS = 1024
_WARMUP_MAX_ITERATIONS = 4096
_POSITION_GAP_WARN_PCT = 2.0
_HOST_BOUND_WARN_RATIO = 2.0
_BLOCK_SPREAD_WARN_PCT = 3.0
# Normal-consistency scale factors for log-space robust noise and median SE:
# MAD -> sigma: 1 / Phi^-1(0.75) = 1.4826
# IQR -> sigma: Phi^-1(0.75) - Phi^-1(0.25) = 1.349
# median SE / mean SE: sqrt(pi / 2)
# Two-sided 95% normal quantile: 1.96
_MAD_SCALE = 1.4826
_IQR_SCALE = 1.349
_MEDIAN_SE_FACTOR = math.sqrt(math.pi / 2.0)
_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Target:
    """One prepared benchmark target callable and its report metadata."""

    name: str
    launch: Callable[[], object]
    metadata: dict[str, object]


def logical_flops(case: Case) -> int:
    return (
        2
        * case.groups
        * case.operation.weight_count
        * case.rows
        * case.out_features
        * case.in_features
    )


def _alternating_order(names: list[str], index: int) -> list[str]:
    return names[index % 2 :] + names[: index % 2]


def _quantile(sorted_values: list[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def robust_log_scale(log_values: list[float]) -> float:
    """Conservative log-space noise scale: max(stdev, 1.4826*MAD, IQR/1.349)."""

    if len(log_values) < 2:
        return 0.0
    ordered = sorted(log_values)
    med = statistics.median(ordered)
    stdev = statistics.stdev(ordered)
    mad = statistics.median([abs(v - med) for v in ordered])
    iqr = _quantile(ordered, 0.75) - _quantile(ordered, 0.25)
    return max(stdev, _MAD_SCALE * mad, iqr / _IQR_SCALE)


def paired_ratio_summary(
    first_samples: list[float], second_samples: list[float]
) -> dict[str, float]:
    """Paired log-ratio summary (`first / second`, i.e., throughput speedup of `second`)."""

    if not first_samples or len(first_samples) != len(second_samples):
        raise ValueError("paired_ratio_summary requires non-empty equal-length lists")
    log_ratios = [
        math.log(left / right)
        for left, right in zip(first_samples, second_samples, strict=True)
    ]
    med_log = statistics.median(log_ratios)
    sigma = robust_log_scale(log_ratios)
    se = _MEDIAN_SE_FACTOR * sigma / math.sqrt(len(log_ratios))
    half = _Z_95 * se
    return {
        "median": math.exp(med_log),
        "ci_95_low": math.exp(med_log - half),
        "ci_95_high": math.exp(med_log + half),
        "ci_95_half_width_pct": (math.exp(half) - 1.0) * 100.0,
        "se_pct": (math.exp(se) - 1.0) * 100.0,
        "log_sigma": sigma,
    }


def _make_cache_flusher(device: torch.device) -> Callable[[], None]:
    """Return a clean read-only 64 MiB MALL eviction callable.

    Uses a 2D row reduction instead of `zero_()` because Strix Halo's 32 MiB
    MALL is write-back: a 64 MiB write leaves 32 MiB of dirty lines that get
    written back to LPDDR5X during the timed kernel, adding large artificial
    slowdowns and skewing kernel comparisons. Reading 64 MiB into a 4 KiB sink
    evicts MALL at ~210 GB/s (~0.30 ms) without dirtying cache lines.
    """

    cols = _CACHE_FLUSH_BYTES // (_CACHE_FLUSH_ROWS * 4)
    buffer = torch.ones((_CACHE_FLUSH_ROWS, cols), dtype=torch.float32, device=device)
    sink = torch.empty(_CACHE_FLUSH_ROWS, dtype=torch.float32, device=device)

    def flush() -> None:
        torch.sum(buffer, dim=1, out=sink)

    return flush


def _event_time(
    function: Callable[[], object],
    launches: int,
    start: torch.cuda.Event,
    end: torch.cuda.Event,
    flush_cache_fn: Callable[[], None] | None,
) -> tuple[float, float]:
    """Return `(device_ms_per_launch, host_enqueue_us_per_launch)`."""

    if flush_cache_fn is not None:
        # A 64 MiB read-only sweep evicts Strix Halo's 32 MiB MALL without
        # leaving dirty writeback lines and keeps the GPU busy (~0.30 ms) while
        # the timed kernel is enqueued, hiding host dispatch latency.
        flush_cache_fn()
    else:
        # One unmeasured launch keeps the device busy while the measured window
        # is enqueued so host dispatch latency does not appear as device idle time.
        function()
    start.record()
    host_started = time.perf_counter()
    for _ in range(launches):
        function()
    host_elapsed = time.perf_counter() - host_started
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / launches, host_elapsed / launches * 1.0e6


def _resolve_launches(
    functions: Mapping[str, Callable[[], object]],
    names: list[str],
    launches: int,
    *,
    flush_cache: bool,
    start: torch.cuda.Event,
    end: torch.cuda.Event,
) -> int:
    if flush_cache:
        return 1 if launches == 0 else launches
    if launches > 0:
        return launches
    # Prime once so JIT/module setup is excluded from the window-sizing probe.
    for name in names:
        functions[name]()
    torch.cuda.synchronize()
    probe_ms = []
    for name in names:
        device_ms, _ = _event_time(functions[name], 1, start, end, None)
        probe_ms.append(device_ms)
    fastest = max(min(probe_ms), 1.0e-4)
    return min(_AUTO_LAUNCHES_MAX, max(1, math.ceil(_AUTO_TARGET_WINDOW_MS / fastest)))


def _warm_up(
    functions: Mapping[str, Callable[[], object]],
    names: list[str],
    iterations_min: int,
    launches: int,
    seconds_min: float,
    start: torch.cuda.Event,
    end: torch.cuda.Event,
) -> tuple[int, float]:
    """Warm up once until both `iterations_min` and `seconds_min` of device time elapse."""

    if iterations_min == 0 and seconds_min <= 0.0:
        return 0, 0.0

    def run_batch(index: int) -> None:
        for name in _alternating_order(names, index):
            for _ in range(launches):
                functions[name]()

    torch.cuda.synchronize()
    iterations = 0
    total = 0.0
    count = max(iterations_min, 1)
    for _ in range(4):
        start.record()
        for index in range(iterations, iterations + count):
            run_batch(index)
        iterations += count
        end.record()
        end.synchronize()
        seconds = float(start.elapsed_time(end)) / 1.0e3
        total += seconds
        rate = seconds / count
        if total >= seconds_min or rate <= 0:
            break
        count = int(
            min(
                _WARMUP_MAX_ITERATIONS,
                max(1, math.ceil((seconds_min - total) / rate)),
            )
        )
    return iterations, total


def _summary(samples: list[float], flops: int) -> dict[str, object]:
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("timing samples must be finite and positive")
    median_ms = statistics.median(samples)
    log_values = [math.log(v) for v in samples]
    sigma = robust_log_scale(log_values)
    median_se = _MEDIAN_SE_FACTOR * sigma / math.sqrt(len(samples))
    return {
        "samples_ms": samples,
        "median_ms": median_ms,
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.pstdev(samples),
        "log_sigma": sigma,
        "median_se_pct": (math.exp(median_se) - 1.0) * 100.0,
        "median_tflops": flops / (median_ms * 1.0e9),
    }


def measure(
    functions: Mapping[str, Callable[[], object]],
    *,
    warmup: int,
    warmup_seconds: float,
    repeats: int,
    launches: int,
    flops: int,
    blocks: int = 1,
    flush_cache: bool = False,
    select_sample: Callable[[int], None] | None = None,
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    """Time two targets on alternating paired samples across balanced blocks."""

    names = list(functions)
    if len(names) != 2:
        raise ValueError("a benchmark must contain exactly two targets")
    if repeats < 2 or repeats % 2:
        raise ValueError("measure requires an even sample count for position balance")
    if blocks < 1:
        raise ValueError("measure requires at least one block")
    if launches < 0:
        raise ValueError("launches must be non-negative (0 selects auto)")

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    flush_cache_fn = _make_cache_flusher(torch.device("cuda")) if flush_cache else None

    if select_sample is not None:
        select_sample(0)
    effective_launches = _resolve_launches(
        functions,
        names,
        launches,
        flush_cache=flush_cache,
        start=start,
        end=end,
    )
    warmup_iterations, warmup_elapsed = _warm_up(
        functions, names, warmup, effective_launches, warmup_seconds, start, end
    )

    samples: dict[str, list[float]] = {name: [] for name in names}
    host_samples: dict[str, list[float]] = {name: [] for name in names}
    positions: dict[str, dict[str, list[float]]] = {
        name: {"first": [], "second": []} for name in names
    }
    sample_orders: list[list[str]] = []
    block_medians: list[dict[str, object]] = []
    for block in range(blocks):
        block_samples: dict[str, list[float]] = {name: [] for name in names}
        for index in range(repeats):
            if select_sample is not None:
                select_sample(index)
            current_order = _alternating_order(names, index + block)
            sample_orders.append(current_order)
            for position, name in enumerate(current_order):
                device_ms, host_us = _event_time(
                    functions[name], effective_launches, start, end, flush_cache_fn
                )
                samples[name].append(device_ms)
                host_samples[name].append(host_us)
                block_samples[name].append(device_ms)
                positions[name]["first" if position == 0 else "second"].append(
                    device_ms
                )
        block_medians.append(
            {
                "block": block + 1,
                "starting_target": _alternating_order(names, block)[0],
                "median_ms": {
                    name: statistics.median(block_samples[name]) for name in names
                },
            }
        )

    summaries = {name: _summary(values, flops) for name, values in samples.items()}
    host_launch_us = {name: statistics.median(host_samples[name]) for name in names}
    device_over_host = {
        name: cast(float, summaries[name]["median_ms"])
        * 1.0e3
        / max(host_launch_us[name], 1.0e-3)
        for name in names
    }
    position_medians = {
        name: {
            position: statistics.median(values) if values else None
            for position, values in positions[name].items()
        }
        for name in names
    }
    # For routed samples, an odd block count maps even vs odd route vectors to
    # opposite positions, so position_gap would conflate route variance with order.
    position_balanced = select_sample is None or blocks % 2 == 0
    position_gap = {
        name: (
            None
            if not position_balanced
            or position_medians[name]["first"] is None
            or position_medians[name]["second"] is None
            else (
                cast(float, position_medians[name]["second"])
                / cast(float, position_medians[name]["first"])
                - 1.0
            )
            * 100.0
        )
        for name in names
    }
    return (
        summaries,
        {
            "sample_count": repeats * blocks,
            "samples_per_block": repeats,
            "blocks": blocks,
            "sample_unit": "route_vector" if select_sample else "launch",
            "warmup": warmup,
            "warmup_iterations": warmup_iterations,
            "warmup_seconds": warmup_elapsed,
            "launches_per_sample": effective_launches,
            "launches_auto": launches == 0,
            "flush_cache": flush_cache,
            "flush_cache_bytes": _CACHE_FLUSH_BYTES if flush_cache else 0,
            "pipelined_first_launch": not flush_cache,
            "sample_order": sample_orders,
            "host_launch_us": host_launch_us,
            "device_over_host_ratio": device_over_host,
            "host_bound": {
                name: device_over_host[name] < _HOST_BOUND_WARN_RATIO for name in names
            },
            "position_balanced": position_balanced,
            "position_counts": {
                name: {
                    position: len(values)
                    for position, values in positions[name].items()
                }
                for name in names
            },
            "position_medians_ms": position_medians,
            "position_gap_pct": position_gap,
            "block_medians": block_medians,
        },
    )


def stability_warnings(
    names: Iterable[str],
    protocol: Mapping[str, object],
    block_spread_pct: float | None,
) -> list[str]:
    warnings = []
    gaps = cast(Mapping[str, float | None], protocol["position_gap_pct"])
    for name in names:
        gap = gaps[name]
        if gap is not None and abs(gap) > _POSITION_GAP_WARN_PCT:
            warnings.append(f"{name} alternation-position gap {gap:+.1f}%")
    bound = cast(Mapping[str, bool], protocol["host_bound"])
    ratios = cast(Mapping[str, float], protocol["device_over_host_ratio"])
    for name in names:
        if bound[name]:
            warnings.append(f"{name} host-bound at {ratios[name]:.2f}x device/host")
    if block_spread_pct is not None and block_spread_pct > _BLOCK_SPREAD_WARN_PCT:
        warnings.append(f"block ratio spread {block_spread_pct:.1f}%")
    return warnings


def device_info() -> dict[str, object]:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "name": properties.name,
        "architecture": getattr(properties, "gcnArchName", None),
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }


def write_report(path: Path, report: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def release_cuda() -> None:
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
