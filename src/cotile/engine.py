"""Unified CoTile archive ingestion and double-buffered shared-memory batch cutout engine (.ctile)."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .codecs import auto_select_group_tiles, decode_tile, encode_array, prepare_decoder
from .container import (
    CONTAINER_EXT,
    MAGIC_CTILE,
    ContainerIndex,
    read_container_index,
    write_multiband_container,
)
from .layouts import LAYOUT_REGISTRY
from .native_io import native_io_available, pread_extents_batch, stitch_cutouts_native
from .parallel_decode import (
    MAX_TILES_PER_WAVE,
    dtype_code_for_codec,
    get_shared_decode_pool,
)
from .planner import IOConfig, coalesce_ranges
from .verify import bits_equal


def _tile_bounds(tile_idx: int, nb_x: int, tile_px: int, img_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    ty, tx = divmod(tile_idx, nb_x)
    y0 = ty * tile_px
    x0 = tx * tile_px
    y1 = min(img_shape[0], y0 + tile_px)
    x1 = min(img_shape[1], x0 + tile_px)
    return y0, x0, y1, x1


@dataclass
class _PlannedContainer:
    cid: str
    idx: ContainerIndex
    fd: int
    ch_ids: list[int]
    r_indices: list[int]
    req_tiles: dict[int, list[tuple[int, int]]]
    items_sorted: np.ndarray
    offs: np.ndarray
    lens: np.ndarray
    ext_o: np.ndarray
    ext_l: np.ndarray
    fds: np.ndarray
    used_scan_fallback: bool


class CoTileArchive:
    """High-level interface for writing and querying multi-channel `.ctile` archives."""

    def __init__(self, archive_dir: Path, manifest: dict[str, Any]) -> None:
        self.archive_dir = Path(archive_dir)
        self.manifest = manifest
        self._container_map: dict[str, Path] = {
            c["container_id"]: self.archive_dir / c["filename"]
            for c in manifest["containers"]
        }
        self._index_cache: dict[str, ContainerIndex] = {}
        self._decoder_cache: dict[tuple[str, int], Any] = {}
        self.last_batch_output_bytes: int = 0
        self.last_batch_stats: dict[str, Any] = {}

    def __enter__(self) -> "CoTileArchive":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._decoder_cache.clear()
        self._index_cache.clear()

    @classmethod
    def ingest_arrays(
        cls,
        groups: Sequence[tuple[str, Sequence[tuple[str, np.ndarray]]]],
        archive_dir: Path,
        *,
        tile_px: int = 32,
        codec: str = "auto",
        layout: str = "hilbert_bundle",
        group_tiles: int | str = "auto",
        verify_lossless: bool = True,
    ) -> dict[str, Any]:
        """Ingest multi-channel 2D numpy arrays into self-contained `.ctile` containers.

        `groups`: sequence of `(container_id, [(channel_name, arr_2d), ...])`.
        When `group_tiles="auto"`, runs 10% deterministic sampling under an 8% ChunkMeta cap
        to select the super-tile side length (Section 3.3).
        """
        if layout not in LAYOUT_REGISTRY:
            raise ValueError(f"Unknown layout {layout!r}; expected one of {sorted(LAYOUT_REGISTRY)}")
        archive_dir = Path(archive_dir)
        archive_dir.mkdir(parents=True, exist_ok=True)
        layout_fn = LAYOUT_REGISTRY[layout]

        if isinstance(group_tiles, str) and group_tiles.lower() == "auto":
            all_planes = [arr for _cid, ch_list in groups for _cn, arr in ch_list]
            resolved_gt, _sel_report = auto_select_group_tiles(all_planes, tile_px=tile_px)
        else:
            resolved_gt = int(group_tiles)

        containers_meta: list[dict[str, Any]] = []
        raw_bytes_total = 0
        stored_bytes_total = 0
        t0 = time.perf_counter()

        for cid, ch_list in groups:
            if not ch_list:
                raise ValueError(f"Container {cid!r} has no channels")
            shape = tuple(int(d) for d in ch_list[0][1].shape)
            if len(shape) != 2:
                raise ValueError(f"Expected 2D arrays, got shape {shape} for {cid!r}")
            for cname, arr in ch_list:
                if arr.shape != shape:
                    raise ValueError(f"Channel {cname!r} shape {arr.shape} != {shape} in {cid!r}")

            h, w = shape
            nb_y = (h + tile_px - 1) // tile_px
            nb_x = (w + tile_px - 1) // tile_px

            band_entries: list[dict[str, Any]] = []
            raw_imgs: list[np.ndarray] = []
            for cname, arr in ch_list:
                enc = encode_array(arr, tile_px, codec=codec, group_tiles=resolved_gt)
                fid = f"{cid}_{cname}" if len(ch_list) > 1 else cid
                band_entries.append({
                    "band_name": cname,
                    "frame_id": fid,
                    "source_name": fid,
                    "dtype": arr.dtype,
                    "codec_name": enc.codec_name,
                    "codec_meta": enc.codec_meta,
                    "shared_blob": enc.shared_blob,
                    "payloads": enc.payloads,
                    "tile_groups": enc.tile_groups,
                })
                raw_imgs.append(arr)
                raw_bytes_total += int(arr.nbytes)

            plan = layout_fn(raw_imgs, tile_px, nb_y, nb_x)
            fname = f"{cid}{CONTAINER_EXT}"
            out_path = archive_dir / fname
            wmeta = write_multiband_container(
                out_path,
                shape=shape,
                tile_px=tile_px,
                nb_y=nb_y,
                nb_x=nb_x,
                layout_name=plan.layout_name,
                zone_names=plan.zone_names,
                layout_meta=plan.layout_meta,
                band_entries=band_entries,
                tile_order=plan.tile_order,
                tile_zones=plan.tile_zones,
                magic=MAGIC_CTILE,
            )
            stored_bytes_total += int(wmeta["total_bytes"])
            containers_meta.append({
                "container_id": cid,
                "filename": fname,
                "shape": list(shape),
                "channels": [cn for cn, _ in ch_list],
                "dtype": str(ch_list[0][1].dtype),
                "codec_name": band_entries[0]["codec_name"],
                "total_bytes": int(wmeta["total_bytes"]),
            })

            if verify_lossless:
                idx = read_container_index(out_path)
                ipb = idx.items_per_channel
                for bi, (cname, arr) in enumerate(ch_list):
                    dec_state = prepare_decoder(idx.bands[bi].codec_name, idx.band_shared_blob(bi), idx.bands[bi].codec_meta)
                    with out_path.open("rb") as f:
                        for sti in (0, ipb // 2, ipb - 1):
                            item = bi * ipb + sti
                            f.seek(int(idx.tile_offset[item]))
                            payload = f.read(int(idx.tile_length[item]))
                            y0, x0, y1, x1 = _tile_bounds(sti, nb_x, tile_px, shape)
                            rec = decode_tile(
                                idx.bands[bi].codec_name,
                                payload,
                                int(idx.tile_group[item]),
                                (y1 - y0, x1 - x0),
                                idx.bands[bi].dtype,
                                dec_state,
                                idx.bands[bi].codec_meta,
                            )
                            if not bits_equal(rec, arr[y0:y1, x0:x1]):
                                raise RuntimeError(f"Lossless verification FAILED on {cid}/{cname} tile {sti}")

        manifest = {
            "schema_version": 1,
            "format": "cotile",
            "extension": CONTAINER_EXT,
            "layout": layout,
            "tile_px": int(tile_px),
            "group_tiles": int(resolved_gt),
            "n_containers": len(containers_meta),
            "raw_bytes": int(raw_bytes_total),
            "stored_bytes": int(stored_bytes_total),
            "overall_cr": round(raw_bytes_total / max(1, stored_bytes_total), 4),
            "build_time_s": round(time.perf_counter() - t0, 3),
            "containers": containers_meta,
        }
        (archive_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    @classmethod
    def open(cls, archive_dir: Path) -> "CoTileArchive":
        archive_dir = Path(archive_dir)
        manifest = json.loads((archive_dir / "manifest.json").read_text(encoding="utf-8"))
        return cls(archive_dir, manifest)

    def _get_index(self, container_id: str) -> ContainerIndex:
        idx = self._index_cache.get(container_id)
        if idx is None:
            idx = read_container_index(self._container_map[container_id])
            self._index_cache[container_id] = idx
        return idx

    def _get_decoder(self, container_id: str, band_idx: int) -> Any:
        key = (container_id, band_idx)
        dec = self._decoder_cache.get(key)
        if dec is None:
            idx = self._get_index(container_id)
            spec = idx.bands[band_idx]
            dec = prepare_decoder(spec.codec_name, idx.band_shared_blob(band_idx), spec.codec_meta)
            self._decoder_cache[key] = dec
        return dec

    def query(
        self,
        container_id: str,
        roi: tuple[int, int, int, int],
        *,
        channels: Sequence[int] | None = None,
        io_config: IOConfig | None = None,
    ) -> np.ndarray:
        """Read a single multi-channel cutout `(C, H, W)` for `roi=(y0, x0, y1, x1)`."""
        return self.query_batch([(container_id, roi)], channels=channels, io_config=io_config)[0]

    def query_batch(
        self,
        requests: Sequence[tuple[str, tuple[int, int, int, int]]],
        *,
        channels: Sequence[int] | None = None,
        io_config: IOConfig | None = None,
        materialize_outputs: bool = True,
    ) -> list[np.ndarray]:
        """Execute a batch of `(container_id, (y0, x0, y1, x1))` cutouts.

        Implements Sections 3.4--3.5:
          1. Deduplicate hit tiles per container and coalesce extents with threshold tau + scan fallback.
          2. Partition containers into waves (mixing up to `container_wave_size` containers per wave).
          3. Overlap Wave w+1 batched C++ pread into alternating MAP_SHARED slot (S0/S1) with
             Wave w zero-copy multi-process decode and native C++ stitching.
        """
        t_start = time.perf_counter()
        cfg = io_config or IOConfig()
        results: list[np.ndarray | None] | None = ([None] * len(requests)) if materialize_outputs else None
        if not requests:
            self.last_batch_output_bytes = 0
            self.last_batch_stats = {"total_time_s": 0.0, "n_waves": 0, "n_extents": 0, "disk_read_bytes": 0}
            return []

        by_c: dict[str, list[int]] = {}
        for ri, (cid, _roi) in enumerate(requests):
            by_c.setdefault(cid, []).append(ri)

        gap_lim = cfg.effective_gap_bridge_bytes()
        planned: list[_PlannedContainer] = []
        open_fds: list[int] = []
        total_extents = 0
        total_disk_bytes = 0
        scan_fallback_cnt = 0

        try:
            # Stage 1: Plan LBA-coalesced extents per container
            for cid in sorted(by_c.keys()):
                r_indices = by_c[cid]
                idx = self._get_index(cid)
                ipb = idx.items_per_channel
                ch_ids = list(channels) if channels is not None else list(range(idx.n_channels))
                needed_items: set[int] = set()
                req_tiles: dict[int, list[tuple[int, int]]] = {}

                for ri in r_indices:
                    y0, x0, y1, x1 = requests[ri][1]
                    ty0 = max(0, y0 // idx.tile_px)
                    ty1 = min(idx.nb_y - 1, (y1 - 1) // idx.tile_px)
                    tx0 = max(0, x0 // idx.tile_px)
                    tx1 = min(idx.nb_x - 1, (x1 - 1) // idx.tile_px)
                    sp = [ty * idx.nb_x + tx for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
                    req_tiles[ri] = [(bi, sti) for bi in ch_ids for sti in sp]
                    for bi in ch_ids:
                        base = bi * ipb
                        for sti in sp:
                            needed_items.add(base + sti)

                items_sorted = np.asarray(sorted(needed_items), dtype=np.int32)
                offs = idx.tile_offset[items_sorted].astype(np.int64)
                lens = idx.tile_length[items_sorted].astype(np.int64)
                z0 = idx.zones[0] if idx.zones else None
                ext_o, ext_l, used_fb = coalesce_ranges(
                    offs,
                    lens,
                    gap_bridge_bytes=gap_lim,
                    max_extent_bytes=cfg.max_extent_bytes,
                    zone_offset=z0.offset if z0 is not None else None,
                    zone_length=z0.length if z0 is not None else None,
                    scan_fallback=cfg.scan_fallback,
                )
                fd = os.open(str(idx.path), os.O_RDONLY)
                open_fds.append(fd)
                if cfg.fadvise_random and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    except OSError:
                        pass
                fds_arr = np.full(ext_l.size, fd, dtype=np.int32)
                total_extents += int(ext_l.size)
                total_disk_bytes += int(np.sum(ext_l))
                if used_fb:
                    scan_fallback_cnt += 1
                planned.append(_PlannedContainer(
                    cid=cid,
                    idx=idx,
                    fd=fd,
                    ch_ids=ch_ids,
                    r_indices=r_indices,
                    req_tiles=req_tiles,
                    items_sorted=items_sorted,
                    offs=offs,
                    lens=lens,
                    ext_o=ext_o,
                    ext_l=ext_l,
                    fds=fds_arr,
                    used_scan_fallback=used_fb,
                ))

            # Stage 2: Group containers into waves bounded by slot capacity & container cap
            use_fast_stitch = bool(cfg.use_native_io and native_io_available())
            use_shm_pool = bool(cfg.use_shm_pool and int(cfg.decode_threads) > 1)
            pool = get_shared_decode_pool(cfg.decode_threads) if use_shm_pool else None

            max_c_wave = max(1, int(cfg.container_wave_size)) if cfg.interleave_containers else 1
            slot_cap = pool.slot_bytes if pool is not None else (512 * 1024 * 1024)
            out_cap = pool.out_arena_cap if pool is not None else (512 * 1024 * 1024)
            io_limit = max(1024 * 1024, slot_cap - 8 * 1024 * 1024)  # 504 MiB at default 512 MiB slot

            waves: list[list[_PlannedContainer]] = []
            cur_w: list[_PlannedContainer] = []
            cur_io_b = 0
            cur_out_b = 0
            cur_tiles = 0
            for pc in planned:
                c_io = int(np.sum(pc.ext_l))
                c_nt = int(pc.items_sorted.size)
                max_isz = max(b.dtype.itemsize for b in pc.idx.bands)
                c_ob = c_nt * pc.idx.tile_px * pc.idx.tile_px * max_isz
                if cur_w and (
                    len(cur_w) >= max_c_wave
                    or (cur_io_b + c_io) > io_limit
                    or (cur_out_b + c_ob) > out_cap
                    or (cur_tiles + c_nt) > MAX_TILES_PER_WAVE
                ):
                    waves.append(cur_w)
                    cur_w = []
                    cur_io_b = 0
                    cur_out_b = 0
                    cur_tiles = 0
                cur_w.append(pc)
                cur_io_b += c_io
                cur_out_b += c_ob
                cur_tiles += c_nt
            if cur_w:
                waves.append(cur_w)

            def _read_wave(
                wave_pcs: list[_PlannedContainer], slot_idx: int
            ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], int | None, float]:
                fds_p: list[np.ndarray] = []
                offs_p: list[np.ndarray] = []
                lens_p: list[np.ndarray] = []
                ext_ranges: list[tuple[int, int]] = []
                cur_e = 0
                tot_b = 0
                for pc in wave_pcs:
                    ne = int(pc.ext_l.size)
                    ext_ranges.append((cur_e, cur_e + ne))
                    cur_e += ne
                    if ne > 0:
                        fds_p.append(pc.fds)
                        offs_p.append(pc.ext_o)
                        lens_p.append(pc.ext_l)
                        tot_b += int(np.sum(pc.ext_l))
                if cur_e == 0:
                    sb = pool.io_slot_view(slot_idx)[1] if pool is not None else None
                    return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int64), ext_ranges, sb, 0.0

                fds_cat = fds_p[0] if len(fds_p) == 1 else np.concatenate(fds_p)
                offs_cat = offs_p[0] if len(offs_p) == 1 else np.concatenate(offs_p)
                lens_cat = lens_p[0] if len(lens_p) == 1 else np.concatenate(lens_p)

                dst_view = None
                shm_base = None
                if pool is not None and tot_b <= io_limit:
                    dst_view, shm_base = pool.io_slot_view(slot_idx)

                t0 = time.perf_counter()
                buf, boffs = pread_extents_batch(
                    fds_cat, offs_cat, lens_cat, dst_u8=dst_view, qd=cfg.qd, use_native=cfg.use_native_io
                )
                return buf, boffs, ext_ranges, shm_base, time.perf_counter() - t0

            def _stitch_from_tile_ptrs(pc: _PlannedContainer, ptr_of_item: dict[int, int]) -> int:
                idx = pc.idx
                ipb = idx.items_per_channel
                ny, nx = idx.shape
                tp, nb_x = idx.tile_px, idx.nb_x
                dt_out = idx.bands[pc.ch_ids[0]].dtype
                itemsize = dt_out.itemsize
                do_bswap = (dt_out.byteorder == ">")
                n_ch = len(pc.ch_ids)
                useful_b = 0

                if use_fast_stitch and itemsize in (2, 4):
                    slot_of_item: dict[int, int] = {}
                    ptrs_l: list[int] = []
                    ty0s: list[int] = []
                    tx0s: list[int] = []
                    ths: list[int] = []
                    tws: list[int] = []
                    for item, p_val in ptr_of_item.items():
                        slot_of_item[item] = len(ptrs_l)
                        ptrs_l.append(p_val)
                        sti = item % ipb
                        ty, tx = divmod(sti, nb_x)
                        ty0, tx0 = ty * tp, tx * tp
                        ty0s.append(ty0)
                        tx0s.append(tx0)
                        ths.append(tp if ty0 + tp <= ny else ny - ty0)
                        tws.append(tp if tx0 + tp <= nx else nx - tx0)

                    tile_ptrs = np.asarray(ptrs_l, dtype=np.uint64)
                    tile_y0_a = np.asarray(ty0s, dtype=np.int32)
                    tile_x0_a = np.asarray(tx0s, dtype=np.int32)
                    tile_h_a = np.asarray(ths, dtype=np.int32)
                    tile_w_a = np.asarray(tws, dtype=np.int32)

                    n_planes = len(pc.r_indices) * n_ch
                    out_arrs: list[tuple[int, np.ndarray]] = []
                    out_ptrs = np.empty(n_planes, dtype=np.uint64)
                    ry0s = np.empty(n_planes, dtype=np.int32)
                    rx0s = np.empty(n_planes, dtype=np.int32)
                    ry1s = np.empty(n_planes, dtype=np.int32)
                    rx1s = np.empty(n_planes, dtype=np.int32)
                    r_starts = np.empty(n_planes + 1, dtype=np.int32)
                    r_slots: list[int] = []
                    pi = 0
                    pos = 0
                    for ri in pc.r_indices:
                        ry0, rx0, ry1, rx1 = requests[ri][1]
                        out = np.empty((n_ch, ry1 - ry0, rx1 - rx0), dtype=dt_out)
                        out_arrs.append((ri, out))
                        by_band_sp: dict[int, list[int]] = {}
                        for bi, sti in pc.req_tiles[ri]:
                            by_band_sp.setdefault(bi, []).append(sti)
                        for ci_local, bi in enumerate(pc.ch_ids):
                            out_ptrs[pi] = int(out[ci_local].ctypes.data)
                            ry0s[pi], rx0s[pi], ry1s[pi], rx1s[pi] = ry0, rx0, ry1, rx1
                            r_starts[pi] = pos
                            base = bi * ipb
                            for sti in by_band_sp[bi]:
                                r_slots.append(slot_of_item[base + sti])
                                pos += 1
                            pi += 1
                    r_starts[n_planes] = pos

                    stitch_cutouts_native(
                        tile_ptrs, tile_y0_a, tile_x0_a, tile_h_a, tile_w_a,
                        out_ptrs, ry0s, rx0s, ry1s, rx1s, r_starts,
                        np.asarray(r_slots, dtype=np.int32),
                        itemsize, do_bswap,
                    )
                    for ri, out in out_arrs:
                        useful_b += int(out.nbytes)
                        if results is not None:
                            results[ri] = out
                    return useful_b

                # NumPy stitch fallback (e.g., uint8 or when native stitcher unavailable)
                assert pool is not None
                shm_ptr0 = pool.shm_base_ptr
                shm_u8 = pool.shm_u8
                ch_pos = {bi: pos for pos, bi in enumerate(pc.ch_ids)}
                for ri in pc.r_indices:
                    ry0, rx0, ry1, rx1 = requests[ri][1]
                    out = np.empty((n_ch, ry1 - ry0, rx1 - rx0), dtype=dt_out)
                    for bi, sti in pc.req_tiles[ri]:
                        ty0, tx0, ty1, tx1 = _tile_bounds(sti, nb_x, tp, idx.shape)
                        iy0, ix0 = max(ry0, ty0), max(rx0, tx0)
                        iy1, ix1 = min(ry1, ty1), min(rx1, tx1)
                        item = bi * ipb + sti
                        o_off = ptr_of_item[item] - shm_ptr0
                        le_dt = np.dtype(idx.bands[bi].codec_meta["le_dtype"])
                        tile_bytes = (ty1 - ty0) * (tx1 - tx0) * le_dt.itemsize
                        t_arr = shm_u8[o_off : o_off + tile_bytes].view(le_dt).reshape((ty1 - ty0, tx1 - tx0))
                        if t_arr.dtype != dt_out:
                            t_arr = t_arr.astype(dt_out)
                        out[ch_pos[bi], iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = t_arr[
                            iy0 - ty0 : iy1 - ty0, ix0 - tx0 : ix1 - tx0
                        ]
                    useful_b += int(out.nbytes)
                    if results is not None:
                        results[ri] = out
                return useful_b

            def _process_single_container_fallback(
                pc: _PlannedContainer, io_buf: np.ndarray, bo_sub: np.ndarray
            ) -> int:
                idx = pc.idx
                ipb = idx.items_per_channel
                slab_mv = memoryview(io_buf)
                ext_idx_arr = np.searchsorted(pc.ext_o, pc.offs, side="right") - 1
                tile_buf_offs = bo_sub[ext_idx_arr] + (pc.offs - pc.ext_o[ext_idx_arr])
                active_bands = sorted({int(i) // ipb for i in pc.items_sorted})
                dec_states = {bi: self._get_decoder(pc.cid, bi) for bi in active_bands}

                decoded_tiles: dict[int, np.ndarray] = {}
                for pos in range(int(pc.items_sorted.size)):
                    item = int(pc.items_sorted[pos])
                    bi, sti = divmod(item, ipb)
                    bo = int(tile_buf_offs[pos])
                    fl = int(pc.lens[pos])
                    y0, x0, y1, x1 = _tile_bounds(sti, idx.nb_x, idx.tile_px, idx.shape)
                    spec = idx.bands[bi]
                    decoded_tiles[item] = decode_tile(
                        spec.codec_name,
                        bytes(slab_mv[bo : bo + fl]),
                        int(idx.tile_group[item]),
                        (y1 - y0, x1 - x0),
                        spec.dtype,
                        dec_states[bi],
                        spec.codec_meta,
                    )

                dt_out = idx.bands[pc.ch_ids[0]].dtype
                ch_pos = {bi: pos for pos, bi in enumerate(pc.ch_ids)}
                useful_b = 0
                for ri in pc.r_indices:
                    ry0, rx0, ry1, rx1 = requests[ri][1]
                    out = np.empty((len(pc.ch_ids), ry1 - ry0, rx1 - rx0), dtype=dt_out)
                    for bi, sti in pc.req_tiles[ri]:
                        ty0, tx0, ty1, tx1 = _tile_bounds(sti, idx.nb_x, idx.tile_px, idx.shape)
                        iy0, ix0 = max(ry0, ty0), max(rx0, tx0)
                        iy1, ix1 = min(ry1, ty1), min(rx1, tx1)
                        tile_arr = decoded_tiles[bi * ipb + sti]
                        out[ch_pos[bi], iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = tile_arr[
                            iy0 - ty0 : iy1 - ty0, ix0 - tx0 : ix1 - tx0
                        ]
                    useful_b += int(out.nbytes)
                    if results is not None:
                        results[ri] = out
                return useful_b

            used_shm_any = False

            def _process_wave(
                wave_pcs: list[_PlannedContainer],
                io_buf: np.ndarray,
                buf_offs: np.ndarray,
                ext_ranges: list[tuple[int, int]],
                shm_slot_base: int | None,
            ) -> int:
                nonlocal used_shm_any
                wave_shm_ok = (
                    pool is not None
                    and (shm_slot_base is not None or io_buf.size == 0)
                    and all(
                        all(dtype_code_for_codec(b.codec_name, b.codec_meta) is not None for b in pc.idx.bands)
                        for pc in wave_pcs
                    )
                )
                if not wave_shm_ok:
                    return sum(
                        _process_single_container_fallback(pc, io_buf, buf_offs[e0:e1])
                        for pc, (e0, e1) in zip(wave_pcs, ext_ranges)
                    )

                assert pool is not None
                assert shm_slot_base is not None or io_buf.size == 0
                slot_base = shm_slot_base if shm_slot_base is not None else pool.io_slot0_off
                out_cursor = pool.out_arena_off
                shm_ptr0 = pool.shm_base_ptr

                sids_l: list[int] = []
                gids_l: list[int] = []
                coffs_l: list[int] = []
                clens_l: list[int] = []
                ooffs_l: list[int] = []
                nels_l: list[int] = []
                dtcs_l: list[int] = []
                per_c_ptrs: list[dict[int, int]] = []

                with pool.lock:
                    for pc, (e0, e1) in zip(wave_pcs, ext_ranges):
                        idx = pc.idx
                        ipb = idx.items_per_channel
                        ny, nx = idx.shape
                        tp, nb_x = idx.tile_px, idx.nb_x
                        bo_sub = buf_offs[e0:e1]

                        band_sids: list[int] = []
                        band_dtcs: list[int] = []
                        band_isz: list[int] = []
                        for bi, spec in enumerate(idx.bands):
                            dtc = dtype_code_for_codec(spec.codec_name, spec.codec_meta)
                            assert dtc is not None
                            bsid = pool.ensure_codec_registered(
                                spec.codec_name, (str(idx.path), int(bi)), idx.band_shared_blob(bi)
                            )
                            band_sids.append(bsid)
                            band_dtcs.append(dtc)
                            band_isz.append(np.dtype(spec.codec_meta["le_dtype"]).itemsize)

                        ext_idx_arr = np.searchsorted(pc.ext_o, pc.offs, side="right") - 1
                        tile_buf_offs = bo_sub[ext_idx_arr] + (pc.offs - pc.ext_o[ext_idx_arr])
                        ptr_map: dict[int, int] = {}

                        for pos in range(int(pc.items_sorted.size)):
                            item = int(pc.items_sorted[pos])
                            bi, sti = divmod(item, ipb)
                            ty, tx = divmod(sti, nb_x)
                            th = tp if (ty + 1) * tp <= ny else ny - ty * tp
                            tw = tp if (tx + 1) * tp <= nx else nx - tx * tp
                            n_el = th * tw
                            n_ob = n_el * band_isz[bi]

                            sids_l.append(band_sids[bi])
                            gids_l.append(int(idx.tile_group[item]))
                            coffs_l.append(slot_base + int(tile_buf_offs[pos]))
                            clens_l.append(int(pc.lens[pos]))
                            ooffs_l.append(out_cursor)
                            nels_l.append(n_el)
                            dtcs_l.append(band_dtcs[bi])
                            ptr_map[item] = shm_ptr0 + out_cursor
                            out_cursor += n_ob

                        per_c_ptrs.append(ptr_map)

                    n_wt = len(sids_l)
                    if n_wt > MAX_TILES_PER_WAVE or (out_cursor - pool.out_arena_off) > pool.out_arena_cap:
                        return sum(
                            _process_single_container_fallback(pc, io_buf, buf_offs[e0:e1])
                            for pc, (e0, e1) in zip(wave_pcs, ext_ranges)
                        )

                    if n_wt > 0:
                        desc = pool.desc_arr[:n_wt]
                        desc[:, 0] = sids_l
                        desc[:, 1] = gids_l
                        desc[:, 2] = coffs_l
                        desc[:, 3] = clens_l
                        desc[:, 4] = ooffs_l
                        desc[:, 5] = nels_l
                        desc[:, 6] = dtcs_l
                        pool.decode_wave_in_shm(n_wt, cfg.decode_threads)
                        used_shm_any = True

                    return sum(_stitch_from_tile_ptrs(pc, ptr_map) for pc, ptr_map in zip(wave_pcs, per_c_ptrs))

            # Stage 3: Execute double-buffered wave pipeline (S0/S1 overlap)
            io_time_s = 0.0
            decode_time_s = 0.0
            out_bytes_total = 0
            n_w = len(waves)
            used_pipeline = bool(cfg.pipeline_io_decode and n_w > 1)

            if used_pipeline:
                with ThreadPoolExecutor(max_workers=1) as io_ex:
                    next_fut = io_ex.submit(_read_wave, waves[0], 0)
                    for wi in range(n_w):
                        io_buf, buf_offs, ext_ranges, shm_base, dt_io = next_fut.result()
                        io_time_s += dt_io
                        if wi + 1 < n_w:
                            next_fut = io_ex.submit(_read_wave, waves[wi + 1], (wi + 1) & 1)
                        td0 = time.perf_counter()
                        out_bytes_total += _process_wave(waves[wi], io_buf, buf_offs, ext_ranges, shm_base)
                        decode_time_s += time.perf_counter() - td0
            else:
                for wi, wave_pcs in enumerate(waves):
                    io_buf, buf_offs, ext_ranges, shm_base, dt_io = _read_wave(wave_pcs, wi & 1)
                    io_time_s += dt_io
                    td0 = time.perf_counter()
                    out_bytes_total += _process_wave(wave_pcs, io_buf, buf_offs, ext_ranges, shm_base)
                    decode_time_s += time.perf_counter() - td0
        finally:
            for fd in open_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

        total_time_s = time.perf_counter() - t_start
        self.last_batch_output_bytes = out_bytes_total
        self.last_batch_stats = {
            "total_time_s": round(total_time_s, 6),
            "io_time_s": round(io_time_s, 6),
            "decode_time_s": round(decode_time_s, 6),
            "n_waves": n_w,
            "n_extents": total_extents,
            "disk_read_bytes": total_disk_bytes,
            "useful_output_bytes": out_bytes_total,
            "scan_fallback_containers": scan_fallback_cnt,
            "used_shm_pool": used_shm_any,
            "used_pipeline": used_pipeline,
            "effective_gap_bridge_bytes": gap_lim,
        }
        if results is None:
            return []
        return [r for r in results if r is not None]
