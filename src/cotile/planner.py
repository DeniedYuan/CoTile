"""Threshold-calibrated range coalescing, cost-based scan fallback, and offline device calibration.

Implements Section 3.4 of the CoTile paper:
  1. Seek-versus-bridge cost model: tau = t_pos * B_bridge (e.g., ~149 KiB on 4-disk HDD RAID5 at QD=16).
  2. Mixed-gap cold-read probe: 16 KiB blocks with 8--384 KiB gaps over candidate thresholds
     {0, 32, 64, 96, 149, 256} KiB to pick the fastest threshold offline per storage backend.
  3. Range coalescing + cost-based per-container scan fallback (merge into one contiguous sweep
     whenever extra bytes read < saved_reads * tau).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .native_io import native_io_available, pread_extents_batch

_MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class DeviceCostModel:
    """Offline-measured hardware I/O parameters at a given queue depth QD.

    - t_pos_s: incremental positioning latency per non-contiguous extent (seconds)
    - b_bridge_bytes_s: medium-extent transfer bandwidth (bytes/s)
    - b_scan_bytes_s: full-container sequential scan bandwidth (bytes/s)
    """

    t_pos_s: float
    b_bridge_bytes_s: float
    b_scan_bytes_s: float
    min_bridge_bytes: int = 0
    max_bridge_bytes: int = 2 * 1024 * 1024

    @property
    def optimal_gap_bridge_bytes(self) -> int:
        """Break-even gap threshold tau = t_pos * B_bridge."""
        raw = int(round(self.t_pos_s * self.b_bridge_bytes_s))
        return max(self.min_bridge_bytes, min(self.max_bridge_bytes, raw))

    @classmethod
    def for_raid5_hdd(cls, qd: int = 16) -> "DeviceCostModel":
        """Measured 4-disk HDD RAID5 (512 KiB stripe, POSIX_FADV_RANDOM) model from Section 4.1."""
        q = max(1, int(qd))
        if q <= 1:
            return cls(t_pos_s=0.00120, b_bridge_bytes_s=55.0 * _MIB, b_scan_bytes_s=140.0 * _MIB)
        if q <= 4:
            return cls(t_pos_s=0.00080, b_bridge_bytes_s=140.0 * _MIB, b_scan_bytes_s=260.0 * _MIB)
        if q <= 16:
            return cls(t_pos_s=0.00052, b_bridge_bytes_s=280.0 * _MIB, b_scan_bytes_s=420.0 * _MIB)
        return cls(t_pos_s=0.00048, b_bridge_bytes_s=320.0 * _MIB, b_scan_bytes_s=471.44 * _MIB)


@dataclass(frozen=True)
class IOConfig:
    gap_bridge_bytes: int = 149 * 1024
    gap_bridge_mode: str = "adaptive_cost"  # "adaptive_cost" | "fixed" | "none"
    cost_model: DeviceCostModel | None = None
    scan_fallback: bool = True
    max_extent_bytes: int = 0  # 0 = unbounded (paper default); >0 caps single merged extent
    qd: int = 16
    decode_threads: int = 16
    pipeline_io_decode: bool = True
    interleave_containers: bool = True
    container_wave_size: int = 8
    fadvise_random: bool = True
    use_native_io: bool = True
    use_shm_pool: bool = True

    def effective_cost_model(self) -> DeviceCostModel | None:
        if self.cost_model is not None:
            return self.cost_model
        if self.gap_bridge_mode == "adaptive_cost":
            return DeviceCostModel.for_raid5_hdd(self.qd)
        return None

    def effective_gap_bridge_bytes(self) -> int:
        if self.gap_bridge_mode == "none":
            return 0
        cm = self.effective_cost_model()
        if cm is not None and self.gap_bridge_mode == "adaptive_cost":
            return cm.optimal_gap_bridge_bytes
        return max(0, int(self.gap_bridge_bytes))


def coalesce_ranges(
    offsets: np.ndarray,
    lengths: np.ndarray,
    *,
    gap_bridge_bytes: int,
    max_extent_bytes: int = 0,
    zone_offset: int | None = None,
    zone_length: int | None = None,
    scan_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Merge sorted `[offset, offset+length)` ranges whenever `gap <= gap_bridge_bytes`.

    When `scan_fallback=True` and a container still yields multiple extents, upgrades to one
    contiguous sweep of `[zone_offset, zone_offset + zone_length)` whenever
    `extra_bytes < (n_extents - 1) * gap_bridge_bytes` (Section 3.4).

    Returns `(extent_offsets, extent_lengths, used_scan_fallback)`.
    """
    n = int(offsets.size)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), False

    order = np.argsort(offsets, kind="mergesort")
    offs = np.asarray(offsets[order], dtype=np.int64)
    lens = np.asarray(lengths[order], dtype=np.int64)
    ends = offs + lens

    if n == 1:
        return offs.copy(), lens.copy(), False

    gap_lim = max(0, int(gap_bridge_bytes))
    cap = max(0, int(max_extent_bytes))

    if cap == 0:
        # Vectorized gap coalescing: split wherever next_start - running_max_end > gap_lim
        run_ends = np.maximum.accumulate(ends)
        splits = np.flatnonzero((offs[1:] - run_ends[:-1]) > gap_lim) + 1
        n_seg = int(splits.size) + 1
        s_idx = np.empty(n_seg, dtype=np.int64)
        e_idx = np.empty(n_seg, dtype=np.int64)
        s_idx[0] = 0
        s_idx[1:] = splits
        e_idx[:-1] = splits
        e_idx[-1] = n
        ext_o = offs[s_idx]
        ext_l = run_ends[e_idx - 1] - ext_o
    else:
        out_o: list[int] = []
        out_l: list[int] = []
        cur_s = int(offs[0])
        cur_e = int(ends[0])
        for i in range(1, n):
            s = int(offs[i])
            e = int(ends[i])
            if e <= cur_e:
                continue
            if (s - cur_e) <= gap_lim and (e - cur_s) <= cap:
                cur_e = e
            else:
                out_o.append(cur_s)
                out_l.append(cur_e - cur_s)
                cur_s, cur_e = s, e
        out_o.append(cur_s)
        out_l.append(cur_e - cur_s)
        ext_o = np.asarray(out_o, dtype=np.int64)
        ext_l = np.asarray(out_l, dtype=np.int64)

    # Cost-based per-container scan fallback (Section 3.4)
    if (
        scan_fallback
        and gap_lim > 0
        and zone_offset is not None
        and zone_length is not None
        and zone_length > 0
        and ext_o.size > 1
    ):
        planned_bytes = int(np.sum(ext_l))
        extra_bytes = int(zone_length) - planned_bytes
        saved_reads = int(ext_o.size) - 1
        if extra_bytes < saved_reads * gap_lim:
            if cap > 0 and zone_length > cap:
                co: list[int] = []
                cl: list[int] = []
                pos = int(zone_offset)
                end = pos + int(zone_length)
                while pos < end:
                    ln = min(cap, end - pos)
                    co.append(pos)
                    cl.append(ln)
                    pos += ln
                return np.asarray(co, dtype=np.int64), np.asarray(cl, dtype=np.int64), True
            return (
                np.array([int(zone_offset)], dtype=np.int64),
                np.array([int(zone_length)], dtype=np.int64),
                True,
            )

    return ext_o, ext_l, False


def calibrate_device_gap_threshold(
    probe_target: Path | str,
    *,
    qd: int = 16,
    candidate_gaps_kib: tuple[int, ...] = (0, 32, 64, 96, 149, 256),
    repeats: int = 3,
    region_mib: int = 128,
    read_size_kib: int = 16,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Offline mixed-gap cold-read probe to calibrate gap threshold tau on a storage backend.

    Implements Section 3.4: constructs a deterministic sequence of 16 KiB blocks separated by
    mixed random gaps from {8, 24, 48, 80, 128, 192, 384} KiB, issues cold pread batches with
    POSIX_FADV_RANDOM + POSIX_FADV_DONTNEED across `candidate_gaps_kib`, and picks the fastest.

    `probe_target` may be an existing sample file (>= 8 MiB) or a directory on the target mount
    (in which case a temporary `region_mib` probe file is created and removed automatically).
    """
    target = Path(probe_target)
    created_temp = False
    if target.is_dir() or not target.exists():
        target.mkdir(parents=True, exist_ok=True)
        probe_path = target / f".cotile_calib_{os.getpid()}.bin"
        created_temp = True
        rng_w = np.random.default_rng(20261224)
        chunk = rng_w.integers(0, 255, size=1024 * 1024, dtype=np.uint8).tobytes()
        n_mib = max(8, int(region_mib))
        with probe_path.open("wb") as f:
            for _ in range(n_mib):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
    else:
        probe_path = target

    try:
        fsize = probe_path.stat().st_size
        span = min(fsize, max(8 * 1024 * 1024, int(region_mib) * 1024 * 1024))
        if span < 8 * 1024 * 1024:
            raise ValueError(f"Probe file too small ({fsize} bytes); need >= 8 MiB")

        rng = np.random.default_rng(20261224)
        offs_l: list[int] = []
        lens_l: list[int] = []
        cur = 0
        blk = int(read_size_kib) * 1024
        while cur + blk <= span:
            offs_l.append(cur)
            lens_l.append(blk)
            gap = int(rng.choice([8, 24, 48, 80, 128, 192, 384])) * 1024
            cur += blk + gap
        offs = np.asarray(offs_l, dtype=np.int64)
        lens = np.asarray(lens_l, dtype=np.int64)
        run_ends = np.maximum.accumulate(offs + lens)

        fd = os.open(str(probe_path), os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                except OSError:
                    pass

            use_native = native_io_available()
            results: list[dict[str, Any]] = []
            for gk in candidate_gaps_kib:
                g_lim = max(0, int(gk) * 1024)
                if offs.size == 1:
                    eo, el = offs, lens
                else:
                    splits = np.flatnonzero((offs[1:] - run_ends[:-1]) > g_lim) + 1
                    s_idx = np.empty(splits.size + 1, dtype=np.int64)
                    e_idx = np.empty(splits.size + 1, dtype=np.int64)
                    s_idx[0] = 0
                    s_idx[1:] = splits
                    e_idx[:-1] = splits
                    e_idx[-1] = offs.size
                    eo = offs[s_idx]
                    el = run_ends[e_idx - 1] - eo

                times: list[float] = []
                for _ in range(max(1, int(repeats))):
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                    t0 = time.perf_counter()
                    fds_arr = np.full(eo.size, fd, dtype=np.int32)
                    pread_extents_batch(fds_arr, eo, el, qd=max(1, int(qd)), use_native=use_native)
                    times.append(time.perf_counter() - t0)

                results.append({
                    "gap_kib": int(gk),
                    "mean_s": round(float(np.mean(times)), 4),
                    "std_s": round(float(np.std(times, ddof=1)) if len(times) > 1 else 0.0, 4),
                    "read_mib": round(float(el.sum()) / _MIB, 2),
                    "n_extents": int(eo.size),
                })
        finally:
            os.close(fd)
    finally:
        if created_temp and probe_path.exists():
            probe_path.unlink()

    best = min(results, key=lambda d: d["mean_s"])
    report = {
        "probe_target": str(target),
        "qd": int(qd),
        "read_size_kib": int(read_size_kib),
        "region_mib": int(region_mib),
        "best_gap_kib": int(best["gap_kib"]),
        "best_gap_bytes": int(best["gap_kib"]) * 1024,
        "measurements": results,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_io_config(calib_json: Path | None = None, **overrides: Any) -> IOConfig:
    """Load an `IOConfig` from a calibration JSON file (if provided) plus explicit overrides."""
    kw: dict[str, Any] = {}
    if calib_json is not None:
        data = json.loads(Path(calib_json).read_text(encoding="utf-8"))
        gap_b = int(data["best_gap_bytes"])
        kw["gap_bridge_bytes"] = gap_b
        kw["gap_bridge_mode"] = "none" if gap_b == 0 else "fixed"
        if "qd" in data and "qd" not in overrides:
            kw["qd"] = int(data["qd"])
    kw.update(overrides)
    return IOConfig(**kw)
