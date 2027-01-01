"""Lossless round-trip, SHM wave-pipeline, layout, codec, and cost-model planner tests for CoTile."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from cotile import (
    CONTAINER_EXT,
    LAYOUT_REGISTRY,
    MAGIC_CTILE,
    CoTileArchive,
    DeviceCostModel,
    IOConfig,
    auto_select_group_tiles,
    bits_equal,
    calibrate_device_gap_threshold,
    coalesce_ranges,
    read_container_index,
)
from cotile.native_io import native_io_available
from cotile.parallel_decode import dtype_code_for_codec, native_decode_available


def test_bits_equal_special_float32() -> None:
    raw = np.array(
        [0x7FC01234, 0xFFC0DEAD, 0x7F800001, 0x00000001, 0x80000000, 0x7F800000, 0xFF800000],
        dtype=np.uint32,
    )
    a = raw.view(np.float32)
    b = raw.copy().view(np.float32)
    assert bits_equal(a, b)
    c = np.array([0x7FC01235], dtype=np.uint32).view(np.float32)
    assert not bits_equal(a[:1], c)


@pytest.mark.parametrize("layout", sorted(LAYOUT_REGISTRY.keys()))
def test_roundtrip_float32_all_layouts(tmp_path: Path, layout: str) -> None:
    rng = np.random.default_rng(42)
    g = rng.normal(0.0, 1.0, size=(96, 112)).astype(np.float32)
    r = rng.normal(2.0, 0.5, size=(96, 112)).astype(np.float32)
    g[0, 0] = np.uint32(0x7FC01234).view(np.float32)
    g[1, 1] = np.uint32(0xFFC0DEAD).view(np.float32)
    g[2, 2] = np.uint32(0x7F800001).view(np.float32)
    g[3, 3] = np.uint32(0x80000000).view(np.float32)
    g[4, 4] = np.uint32(0x00000001).view(np.float32)
    g[5, 5] = np.float32(np.inf)
    g[6, 6] = np.float32(-np.inf)

    arch_dir = tmp_path / f"arch_{layout}"
    man = CoTileArchive.ingest_arrays(
        [("sample0", [("g", g), ("r", r)])],
        arch_dir,
        tile_px=32,
        codec="auto",
        layout=layout,
        group_tiles=4,
        verify_lossless=True,
    )
    ctile_path = arch_dir / f"sample0{CONTAINER_EXT}"
    assert ctile_path.exists()
    assert man["extension"] == ".ctile"
    idx = read_container_index(ctile_path)
    assert idx.magic == MAGIC_CTILE
    assert all(b.codec_name == "pcodec_shared" for b in idx.bands)

    with CoTileArchive.open(arch_dir) as arch:
        roi = (0, 0, 70, 90)
        out = arch.query("sample0", roi, io_config=IOConfig(gap_bridge_bytes=64 * 1024, fadvise_random=False))
        gt = np.stack([g[0:70, 0:90], r[0:70, 0:90]], axis=0)
        assert bits_equal(out, gt)


def test_double_buffered_shm_wave_pipeline_bit_exact(tmp_path: Path) -> None:
    """Verify multi-wave double-buffered MAP_SHARED pipeline matches single-threaded fallback bit-for-bit."""
    rng = np.random.default_rng(99)
    groups = []
    gt_map: dict[str, np.ndarray] = {}
    for ci in range(6):
        cid = f"field{ci}"
        g = rng.normal(0.0, 2.0, size=(128, 128)).astype(np.float32)
        r = rng.normal(5.0, 1.0, size=(128, 128)).astype(np.float32)
        g[ci, ci + 1] = np.uint32(0x7FC01234).view(np.float32)
        g[ci + 2, ci] = np.uint32(0x80000000).view(np.float32)
        groups.append((cid, [("g", g), ("r", r)]))
        gt_map[cid] = np.stack([g, r], axis=0)

    arch_dir = tmp_path / "multi_wave"
    CoTileArchive.ingest_arrays(groups, arch_dir, tile_px=32, layout="hilbert_bundle", group_tiles=4)

    reqs = [
        ("field0", (5, 7, 69, 71)),
        ("field1", (30, 20, 94, 84)),
        ("field2", (0, 0, 64, 64)),
        ("field3", (60, 60, 124, 124)),
        ("field4", (16, 48, 80, 112)),
        ("field5", (10, 10, 100, 100)),
    ]

    with CoTileArchive.open(arch_dir) as arch:
        # Force 3 waves (2 containers/wave) across S0/S1 double buffer with multi-process SHM pool
        cfg_pipe = IOConfig(
            gap_bridge_mode="adaptive_cost",
            qd=4,
            decode_threads=4,
            pipeline_io_decode=True,
            interleave_containers=True,
            container_wave_size=2,
            fadvise_random=False,
            use_shm_pool=True,
        )
        outs_pipe = arch.query_batch(reqs, io_config=cfg_pipe)
        stats_pipe = dict(arch.last_batch_stats)

        cfg_serial = IOConfig(
            gap_bridge_mode="none",
            scan_fallback=False,
            qd=1,
            decode_threads=1,
            pipeline_io_decode=False,
            interleave_containers=False,
            fadvise_random=False,
            use_shm_pool=False,
        )
        outs_serial = arch.query_batch(reqs, io_config=cfg_serial)

    assert stats_pipe["n_waves"] == 3
    assert stats_pipe["used_pipeline"] is True
    assert stats_pipe["used_shm_pool"] is True

    for (cid, (y0, x0, y1, x1)), a, b in zip(reqs, outs_pipe, outs_serial):
        gt = gt_map[cid][:, y0:y1, x0:x1]
        assert bits_equal(a, gt)
        assert bits_equal(b, gt)


def test_roundtrip_pcodec_inline_and_auto_group_tiles(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    planes = [rng.normal(0.0, 1.0, size=(128, 128)).astype(np.float32) for _ in range(4)]

    chosen_gt, report = auto_select_group_tiles(planes, tile_px=32, sample_ratio=0.5)
    assert chosen_gt in (1, 4, 16, 64, 256, 1024)
    assert report["chosen"] == chosen_gt

    auto_dir = tmp_path / "auto_gt"
    man = CoTileArchive.ingest_arrays(
        [("s0", [(f"b{i}", planes[i]) for i in range(4)])],
        auto_dir,
        tile_px=32,
        codec="pcodec_shared",
        group_tiles="auto",
        verify_lossless=True,
    )
    assert man["group_tiles"] in (1, 4, 16, 64, 256, 1024)

    inline_dir = tmp_path / "inline_meta"
    CoTileArchive.ingest_arrays(
        [("s0", [(f"b{i}", planes[i]) for i in range(4)])],
        inline_dir,
        tile_px=32,
        codec="pcodec_inline",
        verify_lossless=True,
    )
    idx = read_container_index(inline_dir / "s0.ctile")
    assert all(b.codec_name == "pcodec_inline" for b in idx.bands)
    assert all(len(idx.band_shared_blob(i)) == 0 for i in range(4))
    assert dtype_code_for_codec("pcodec_inline", idx.bands[0].codec_meta) == 10

    got = CoTileArchive.open(inline_dir).query("s0", (17, 23, 110, 121), io_config=IOConfig(fadvise_random=False))
    gt = np.stack([p[17:110, 23:121] for p in planes], axis=0)
    assert bits_equal(got, gt)


def test_roundtrip_int16_uint16_and_uint8(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ct = rng.integers(-1024, 3072, size=(64, 64), dtype=np.int16)
    u16 = rng.integers(0, 65535, size=(64, 64), dtype=np.uint16)
    rgb = [rng.integers(0, 255, size=(64, 80), dtype=np.uint8) for _ in range(3)]

    arch_i16 = tmp_path / "i16"
    CoTileArchive.ingest_arrays([("ct0", [("s0", ct)])], arch_i16, tile_px=32, codec="auto", verify_lossless=True)
    got_i16 = CoTileArchive.open(arch_i16).query("ct0", (10, 12, 60, 62), io_config=IOConfig(fadvise_random=False))
    assert bits_equal(got_i16[0], ct[10:60, 12:62])

    arch_u16 = tmp_path / "u16"
    CoTileArchive.ingest_arrays([("cell0", [("c0", u16)])], arch_u16, tile_px=32, codec="auto", verify_lossless=True)
    got_u16 = CoTileArchive.open(arch_u16).query("cell0", (4, 8, 56, 60), io_config=IOConfig(fadvise_random=False))
    assert bits_equal(got_u16[0], u16[4:56, 8:60])

    arch_u8 = tmp_path / "u8"
    CoTileArchive.ingest_arrays(
        [("img0", [("R", rgb[0]), ("G", rgb[1]), ("B", rgb[2])])],
        arch_u8,
        tile_px=32,
        codec="auto",
        verify_lossless=True,
    )
    idx_u8 = read_container_index(arch_u8 / "img0.ctile")
    assert idx_u8.bands[0].codec_name == "bshuf_zstd"
    got_u8 = CoTileArchive.open(arch_u8).query("img0", (5, 7, 64, 79), io_config=IOConfig(fadvise_random=False))
    gt_u8 = np.stack([c[5:64, 7:79] for c in rgb], axis=0)
    assert bits_equal(got_u8, gt_u8)


def test_cost_model_coalescing_and_calibration(tmp_path: Path) -> None:
    cm = DeviceCostModel.for_raid5_hdd(qd=16)
    # 0.52 ms * 280 MiB/s = 152,673 B (~149 KiB, Section 4.1)
    assert 148 * 1024 <= cm.optimal_gap_bridge_bytes <= 150 * 1024

    offs = np.array([0, 2000, 100_000], dtype=np.int64)
    lens = np.array([1000, 1000, 1000], dtype=np.int64)
    eo, el, fb = coalesce_ranges(offs, lens, gap_bridge_bytes=4096)
    assert list(eo) == [0, 100_000]
    assert list(el) == [3000, 1000]
    assert fb is False

    # Cost-based scan fallback: max_extent_bytes splits two 4000 B extents separated by 500 B;
    # extra_bytes = 8500 - 8000 = 500 < saved_reads (1) * gap (2000) -> upgrades to zone sweep
    eo_fb, el_fb, used_fb = coalesce_ranges(
        np.array([100, 4600], dtype=np.int64),
        np.array([4000, 4000], dtype=np.int64),
        gap_bridge_bytes=2000,
        max_extent_bytes=5000,
        zone_offset=100,
        zone_length=8500,
        scan_fallback=True,
    )
    assert used_fb is True
    assert list(eo_fb) == [100, 5100]
    assert list(el_fb) == [5000, 3500]

    # Mixed-gap cold-read calibration smoke test on an 8 MiB sample file
    rep = calibrate_device_gap_threshold(
        tmp_path,
        qd=2,
        candidate_gaps_kib=(0, 32, 149),
        repeats=1,
        region_mib=8,
    )
    assert rep["best_gap_kib"] in (0, 32, 149)
    assert len(rep["measurements"]) == 3


def test_native_extensions_load() -> None:
    if os.environ.get("COTILE_SKIP_NATIVE_ASSERT") == "1":
        pytest.skip("Native extension assertion skipped via env")
    assert native_io_available()
    assert native_decode_available()
