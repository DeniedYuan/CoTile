#!/usr/bin/env python3
"""Self-contained benchmark, leave-one-out ablation, and optional HDF5/Zarr v3 baseline runner for CoTile."""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cotile import CoTileArchive, IOConfig, bits_equal


def _drop_dir_cache(root: Path) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    for p in root.rglob("*"):
        if p.is_file():
            try:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass


def _make_synthetic_dataset(
    n_containers: int,
    channels: int,
    height: int,
    width: int,
    seed: int = 42,
) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    rng = np.random.default_rng(seed)
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    yy, xx = np.mgrid[0:height, 0:width]
    bg = (100.0 + 0.05 * yy + 0.03 * xx).astype(np.float32)
    for ci in range(n_containers):
        chs = []
        for bi in range(channels):
            arr = (bg + rng.normal(loc=0.0, scale=1.5, size=(height, width))).astype(np.float32)
            chs.append((f"ch{bi}", arr))
        groups.append((f"c{ci:04d}", chs))
    return groups


def _make_queries(
    n_containers: int,
    height: int,
    width: int,
    roi_px: int,
    n_queries: int,
    seed: int = 123,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    rng = np.random.default_rng(seed)
    reqs: list[tuple[str, tuple[int, int, int, int]]] = []
    for _ in range(n_queries):
        ci = int(rng.integers(0, n_containers))
        y0 = int(rng.integers(0, max(1, height - roi_px + 1)))
        x0 = int(rng.integers(0, max(1, width - roi_px + 1)))
        reqs.append((f"c{ci:04d}", (y0, x0, min(height, y0 + roi_px), min(width, x0 + roi_px))))
    return reqs


def _build_and_query_hdf5(
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]],
    reqs: list[tuple[str, tuple[int, int, int, int]]],
    out_dir: Path,
    chunk_px: int,
    workers: int,
) -> tuple[float, Any]:
    import h5py

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_b = 0
    stored_b = 0
    for cid, chs in groups:
        stack = np.stack([arr for _cn, arr in chs], axis=0)
        raw_b += int(stack.nbytes)
        p = out_dir / f"{cid}.h5"
        c_h = min(chunk_px, stack.shape[1])
        c_w = min(chunk_px, stack.shape[2])
        with h5py.File(p, "w") as f:
            f.create_dataset(
                "data",
                data=stack,
                chunks=(stack.shape[0], c_h, c_w),
                compression="gzip",
                compression_opts=3,
                shuffle=True,
            )
        stored_b += p.stat().st_size

    by_c: dict[str, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for ri, (cid, roi) in enumerate(reqs):
        by_c.setdefault(cid, []).append((ri, roi))

    def _run_pass(materialize: bool = False) -> list[np.ndarray] | int:
        outs: list[np.ndarray | None] | None = ([None] * len(reqs)) if materialize else None
        useful = 0

        def _proc(cid: str) -> list[tuple[int, np.ndarray]]:
            res: list[tuple[int, np.ndarray]] = []
            with h5py.File(out_dir / f"{cid}.h5", "r") as f:
                ds = f["data"]
                for ri, (y0, x0, y1, x1) in by_c[cid]:
                    res.append((ri, np.asarray(ds[:, y0:y1, x0:x1])))
            return res

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(by_c)))) as ex:
            for part in ex.map(_proc, sorted(by_c.keys())):
                for ri, arr in part:
                    useful += int(arr.nbytes)
                    if outs is not None:
                        outs[ri] = arr
        return [a for a in outs if a is not None] if outs is not None else useful

    return raw_b / max(1, stored_b), _run_pass


def _build_and_query_zarr3(
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]],
    reqs: list[tuple[str, tuple[int, int, int, int]]],
    out_dir: Path,
    chunk_px: int,
    workers: int,
) -> tuple[float, Any]:
    import zarr
    from zarr.codecs import BloscCodec

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_b = 0
    stored_b = 0
    blosc = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    for cid, chs in groups:
        stack = np.stack([arr for _cn, arr in chs], axis=0)
        raw_b += int(stack.nbytes)
        p = out_dir / f"{cid}.zarr"
        c_h = min(chunk_px, stack.shape[1])
        c_w = min(chunk_px, stack.shape[2])
        arr = zarr.create_array(
            store=p,
            shape=stack.shape,
            dtype=stack.dtype,
            chunks=(stack.shape[0], c_h, c_w),
            shards=stack.shape,
            compressors=blosc,
            overwrite=True,
        )
        arr[:] = stack
        stored_b += sum(fp.stat().st_size for fp in p.rglob("*") if fp.is_file())

    by_c: dict[str, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for ri, (cid, roi) in enumerate(reqs):
        by_c.setdefault(cid, []).append((ri, roi))

    def _run_pass(materialize: bool = False) -> list[np.ndarray] | int:
        outs: list[np.ndarray | None] | None = ([None] * len(reqs)) if materialize else None
        useful = 0

        def _proc(cid: str) -> list[tuple[int, np.ndarray]]:
            res: list[tuple[int, np.ndarray]] = []
            z = zarr.open_array(store=out_dir / f"{cid}.zarr", mode="r")
            for ri, (y0, x0, y1, x1) in by_c[cid]:
                res.append((ri, np.asarray(z[:, y0:y1, x0:x1])))
            return res

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(by_c)))) as ex:
            for part in ex.map(_proc, sorted(by_c.keys())):
                for ri, arr in part:
                    useful += int(arr.nbytes)
                    if outs is not None:
                        outs[ri] = arr
        return [a for a in outs if a is not None] if outs is not None else useful

    return raw_b / max(1, stored_b), _run_pass


def main() -> None:
    ap = argparse.ArgumentParser(description="CoTile benchmark, leave-one-out ablation, and optional baseline runner")
    ap.add_argument("--work-dir", type=Path, required=True, help="Directory for temporary archives and CSV output")
    ap.add_argument("--n-containers", type=int, default=16)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--shape", type=int, nargs=2, default=[512, 512], metavar=("H", "W"))
    ap.add_argument("--roi-px", type=int, default=64)
    ap.add_argument("--n-queries", type=int, default=2000)
    ap.add_argument("--gap-kib", type=int, default=149)
    ap.add_argument("--qd", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--compare-baselines", action="store_true",
                    help="Also benchmark HDF5 (t64) and Zarr v3 (t64) when h5py/zarr are installed")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(args.shape[0]), int(args.shape[1])

    groups = _make_synthetic_dataset(args.n_containers, args.channels, h, w, seed=args.seed)
    reqs = _make_queries(args.n_containers, h, w, args.roi_px, args.n_queries, seed=args.seed + 1)

    arch_specs = {
        "default": ("hilbert_bundle", "pcodec_shared", "auto"),
        "minus_layout": ("band_separated_row_major", "pcodec_shared", "auto"),
        "minus_shared_meta": ("hilbert_bundle", "pcodec_inline", 1),
    }
    arch_dirs: dict[str, Path] = {}
    crs: dict[str, float] = {}
    for name, (layout, codec, gt) in arch_specs.items():
        adir = work_dir / f"arch_{name}"
        man = CoTileArchive.ingest_arrays(
            groups, adir, tile_px=32, codec=codec, layout=layout, group_tiles=gt, verify_lossless=True
        )
        arch_dirs[name] = adir
        crs[name] = float(man["overall_cr"])

    # Verify bit-exact equivalence across all CoTile variants on sample queries
    sample_reqs = reqs[: min(16, len(reqs))]
    ref_outs = CoTileArchive.open(arch_dirs["default"]).query_batch(sample_reqs)
    for name, adir in arch_dirs.items():
        outs = CoTileArchive.open(adir).query_batch(sample_reqs)
        for a, b in zip(ref_outs, outs):
            if not bits_equal(a, b):
                raise RuntimeError(f"Lossless verification failed for {name}")

    io_def = IOConfig(
        gap_bridge_bytes=args.gap_kib * 1024,
        gap_bridge_mode="fixed",
        scan_fallback=True,
        qd=args.qd,
        decode_threads=args.qd,
        pipeline_io_decode=True,
        interleave_containers=True,
    )
    io_no_coal = IOConfig(
        gap_bridge_bytes=0,
        gap_bridge_mode="none",
        scan_fallback=False,
        qd=args.qd,
        decode_threads=args.qd,
        pipeline_io_decode=True,
        interleave_containers=True,
    )
    io_no_pipe_only = IOConfig(
        gap_bridge_bytes=args.gap_kib * 1024,
        gap_bridge_mode="fixed",
        scan_fallback=True,
        qd=args.qd,
        decode_threads=args.qd,
        pipeline_io_decode=False,
        interleave_containers=False,
    )
    io_no_pipe_1thr = IOConfig(
        gap_bridge_bytes=args.gap_kib * 1024,
        gap_bridge_mode="fixed",
        scan_fallback=True,
        qd=1,
        decode_threads=1,
        pipeline_io_decode=False,
        interleave_containers=False,
        use_shm_pool=False,
    )

    runners: list[tuple[str, Path, float, Any]] = []

    def _make_cotile_runner(adir: Path, io_cfg: IOConfig) -> Any:
        def _fn() -> tuple[float, float, int]:
            with CoTileArchive.open(adir) as arch:
                t0 = time.perf_counter()
                arch.query_batch(reqs, io_config=io_cfg, materialize_outputs=False)
                dt = time.perf_counter() - t0
                st = arch.last_batch_stats
                return dt, st["disk_read_bytes"] / (1024.0 ** 2), int(st["n_extents"])
        return _fn

    for cfg_name, akey, io_cfg in (
        ("cotile_default", "default", io_def),
        ("no_layout", "minus_layout", io_def),
        ("no_shared_meta", "minus_shared_meta", io_def),
        ("no_coalesce", "default", io_no_coal),
        ("no_pipe_16thr", "default", io_no_pipe_only),
        ("no_pipe_1thr", "default", io_no_pipe_1thr),
    ):
        runners.append((cfg_name, arch_dirs[akey], crs[akey], _make_cotile_runner(arch_dirs[akey], io_cfg)))

    if args.compare_baselines:
        for bname, builder in (("hdf5_t64", _build_and_query_hdf5), ("zarr3_t64", _build_and_query_zarr3)):
            bdir = work_dir / f"base_{bname}"
            try:
                bcr, bfn = builder(groups, reqs, bdir, 64, args.qd)
                b_outs = bfn(materialize=True)
                for a, b in zip(ref_outs, b_outs[: len(ref_outs)]):
                    if not bits_equal(a, b):
                        raise RuntimeError(f"Lossless verification failed for baseline {bname}")

                def _wrap(fn: Any = bfn) -> tuple[float, float, int]:
                    t0 = time.perf_counter()
                    fn(materialize=False)
                    return time.perf_counter() - t0, 0.0, 0

                runners.append((bname, bdir, bcr, _wrap))
            except ImportError as exc:
                print(f"[skip] {bname}: optional dependency unavailable ({exc})")

    rng = random.Random(args.seed)
    per_run: list[dict[str, Any]] = []
    for r in range(1, args.repeats + 1):
        order = list(runners)
        rng.shuffle(order)
        for cfg_name, cache_dir, cr_val, run_fn in order:
            os.sync()
            _drop_dir_cache(cache_dir)
            dt_s, read_mib, n_ext = run_fn()
            per_run.append({
                "config": cfg_name,
                "round": r,
                "cr": round(cr_val, 4),
                "time_s": round(dt_s, 4),
                "read_mib": round(read_mib, 2),
                "n_extents": n_ext,
            })

    summary: list[dict[str, Any]] = []
    for cfg_name, _dir, cr_val, _fn in runners:
        rows = [row for row in per_run if row["config"] == cfg_name]
        ts = np.array([row["time_s"] for row in rows], dtype=np.float64)
        mean_s = float(np.mean(ts))
        std_s = float(np.std(ts, ddof=1)) if ts.size > 1 else 0.0
        summary.append({
            "config": cfg_name,
            "repeats": args.repeats,
            "cr": round(cr_val, 4),
            "time_mean_s": round(mean_s, 4),
            "time_std_s": round(std_s, 4),
            "read_mib": rows[0]["read_mib"],
            "n_extents": rows[0]["n_extents"],
        })

    for fname, rows in (("per_run.csv", per_run), ("summary.csv", summary)):
        with (work_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    for row in summary:
        print(
            f"{row['config']:18s}  CR={row['cr']:.4f}  "
            f"time={row['time_mean_s']:.4f} +/- {row['time_std_s']:.4f} s  "
            f"read={row['read_mib']:.2f} MiB  extents={row['n_extents']}"
        )


if __name__ == "__main__":
    main()
