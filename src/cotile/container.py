"""CoTile lossless binary container format (.ctile v1; also reads legacy ACO1 v2 archives)."""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CONTAINER_EXT = ".ctile"
MAGIC_CTILE = b"COTL01\x00\x00"
MAGIC_ACO_LEGACY = b"ACO1\x00\x00\x00\x00"
SUPPORTED_MAGICS = (MAGIC_CTILE, MAGIC_ACO_LEGACY)
HEADER_STRUCT = struct.Struct("<8sIIQQ")  # magic, version, flags, footer_offset, footer_len
FOOTER_HDR_STRUCT = struct.Struct("<QQ")  # json_len, shared_blob_len
CONTAINER_VERSION_MULTIBAND = 2


@dataclass(frozen=True)
class ZoneInfo:
    zone_id: int
    name: str
    offset: int
    length: int
    n_tiles: int


@dataclass(frozen=True)
class ChannelSpec:
    band_idx: int
    band_name: str
    frame_id: str
    source_name: str
    dtype: np.dtype
    codec_name: str
    codec_meta: dict[str, Any]
    shared_blob_offset: int
    shared_blob_length: int
    header_meta: str = ""


@dataclass
class ContainerIndex:
    path: Path
    magic: bytes
    version: int
    shape: tuple[int, int]
    tile_px: int
    nb_y: int
    nb_x: int
    layout_name: str
    zones: list[ZoneInfo]
    layout_meta: dict[str, Any]
    tile_zone: np.ndarray     # uint8[n_items]
    tile_offset: np.ndarray   # uint64[n_items]
    tile_length: np.ndarray   # uint32[n_items]
    tile_group: np.ndarray    # uint32[n_items]
    bands: list[ChannelSpec] = field(default_factory=list)
    _shared_blob: bytes = b""

    @property
    def n_channels(self) -> int:
        return len(self.bands)

    @property
    def items_per_channel(self) -> int:
        return self.nb_y * self.nb_x

    def band_shared_blob(self, band_idx: int) -> bytes:
        spec = self.bands[band_idx]
        s = spec.shared_blob_offset
        return self._shared_blob[s : s + spec.shared_blob_length]


def write_multiband_container(
    out_path: Path,
    *,
    shape: tuple[int, int],
    tile_px: int,
    nb_y: int,
    nb_x: int,
    layout_name: str,
    zone_names: dict[int, str],
    layout_meta: dict[str, Any],
    band_entries: list[dict[str, Any]],
    tile_order: list[tuple[int, int]],
    tile_zones: np.ndarray,
    magic: bytes = MAGIC_CTILE,
) -> dict[str, Any]:
    """Write a self-contained multi-channel .ctile binary container.

    Each entry in `band_entries` provides:
      band_name, frame_id, source_name, dtype (np.dtype), codec_name,
      codec_meta (dict), shared_blob (bytes), payloads (list[bytes]),
      tile_groups (np.ndarray[uint32]), optional header_meta (str).
    `tile_order` is a list of `(band_idx, spatial_tile_idx)` in exact physical on-disk order.
    """
    n_bands = len(band_entries)
    ipb = nb_y * nb_x
    n_total = n_bands * ipb
    if len(tile_order) != n_total:
        raise ValueError(f"tile_order length {len(tile_order)} != n_bands * ipb ({n_total})")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    tile_zone = np.asarray(tile_zones, dtype=np.uint8)
    tile_offset = np.zeros(n_total, dtype=np.uint64)
    tile_length = np.zeros(n_total, dtype=np.uint32)
    tile_group = np.zeros(n_total, dtype=np.uint32)

    zone_min: dict[int, int] = {}
    zone_max: dict[int, int] = {}
    zone_cnt: dict[int, int] = {}

    cur = HEADER_STRUCT.size
    with tmp_path.open("wb") as f:
        f.write(b"\x00" * HEADER_STRUCT.size)
        for pos, (bi, sti) in enumerate(tile_order):
            payload = band_entries[bi]["payloads"][sti]
            ln = len(payload)
            idx = bi * ipb + sti
            tile_offset[idx] = cur
            tile_length[idx] = ln
            tile_group[idx] = int(band_entries[bi]["tile_groups"][sti])
            z = int(tile_zone[idx])
            zone_min[z] = min(zone_min.get(z, cur), cur)
            zone_max[z] = max(zone_max.get(z, cur + ln), cur + ln)
            zone_cnt[z] = zone_cnt.get(z, 0) + 1
            f.write(payload)
            cur += ln

        zones_json = [
            {
                "zone_id": int(z),
                "name": str(zone_names.get(z, f"z{z}")),
                "offset": int(zone_min[z]),
                "length": int(zone_max[z] - zone_min[z]),
                "n_tiles": int(zone_cnt[z]),
            }
            for z in sorted(zone_cnt)
        ]

        shared_parts: list[bytes] = []
        shared_off = 0
        bands_json: list[dict[str, Any]] = []
        for bi, be in enumerate(band_entries):
            sb = bytes(be.get("shared_blob", b""))
            shared_parts.append(sb)
            bands_json.append({
                "band_idx": int(bi),
                "band_name": str(be["band_name"]),
                "frame_id": str(be["frame_id"]),
                "source_name": str(be.get("source_name", be["frame_id"])),
                "dtype": str(np.dtype(be["dtype"])),
                "codec_name": str(be["codec_name"]),
                "codec_meta": dict(be["codec_meta"]),
                "shared_blob_offset": int(shared_off),
                "shared_blob_length": int(len(sb)),
                "header_meta": str(be.get("header_meta", "")),
            })
            shared_off += len(sb)

        # Store raw tile index arrays inside footer binary tail right after shared blobs
        arr_blob = (
            tile_zone.tobytes()
            + tile_offset.tobytes()
            + tile_length.tobytes()
            + tile_group.tobytes()
        )
        shared_blob = b"".join(shared_parts)
        footer_json = json.dumps({
            "shape": [int(shape[0]), int(shape[1])],
            "tile_px": int(tile_px),
            "nb_y": int(nb_y),
            "nb_x": int(nb_x),
            "layout_name": str(layout_name),
            "layout_meta": dict(layout_meta),
            "zones": zones_json,
            "bands": bands_json,
            "n_total_items": int(n_total),
            "index_arrays_offset": int(len(shared_blob)),
        }).encode("utf-8")

        full_blob = shared_blob + arr_blob
        footer_offset = cur
        footer_bytes = FOOTER_HDR_STRUCT.pack(len(footer_json), len(full_blob)) + footer_json + full_blob
        f.write(footer_bytes)
        footer_len = len(footer_bytes)

        f.seek(0)
        f.write(HEADER_STRUCT.pack(magic, CONTAINER_VERSION_MULTIBAND, 0, footer_offset, footer_len))

    os.replace(tmp_path, out_path)
    total_bytes = footer_offset + footer_len
    return {
        "path": str(out_path),
        "total_bytes": int(total_bytes),
        "payload_bytes": int(footer_offset - HEADER_STRUCT.size),
        "footer_bytes": int(footer_len),
        "n_bands": n_bands,
        "n_tiles_total": n_total,
    }


def read_container_index(path: Path) -> ContainerIndex:
    """Read header and footer index of a .ctile (or legacy .aco v2) container."""
    p = Path(path)
    with p.open("rb") as f:
        hdr = f.read(HEADER_STRUCT.size)
        if len(hdr) != HEADER_STRUCT.size:
            raise ValueError(f"Truncated container header: {p}")
        magic, version, _flags, footer_offset, footer_len = HEADER_STRUCT.unpack(hdr)
        if magic not in SUPPORTED_MAGICS:
            raise ValueError(f"Unsupported container magic {magic!r} in {p}")
        f.seek(footer_offset)
        fbuf = f.read(footer_len)
        if len(fbuf) != footer_len:
            raise ValueError(f"Truncated container footer: {p}")

    json_len, blob_len = FOOTER_HDR_STRUCT.unpack_from(fbuf, 0)
    j0 = FOOTER_HDR_STRUCT.size
    meta = json.loads(fbuf[j0 : j0 + json_len].decode("utf-8"))
    pos = j0 + json_len

    nb_y, nb_x = int(meta["nb_y"]), int(meta["nb_x"])
    n_bands = int(meta.get("n_bands", len(meta.get("bands", []))))
    n_total = int(meta.get("n_total_items", n_bands * nb_y * nb_x))

    if magic == MAGIC_ACO_LEGACY:
        mv = memoryview(fbuf)
        tile_zone = np.frombuffer(mv[pos : pos + n_total], dtype="<u1").copy()
        pos += n_total
        tile_offset = np.frombuffer(mv[pos : pos + 8 * n_total], dtype="<u8").copy()
        pos += 8 * n_total
        tile_length = np.frombuffer(mv[pos : pos + 4 * n_total], dtype="<u4").copy()
        pos += 4 * n_total
        tile_group = np.frombuffer(mv[pos : pos + 4 * n_total], dtype="<u4").copy()
        pos += 4 * n_total
        shared_blob = bytes(mv[pos : pos + blob_len])
    else:
        blob = fbuf[pos : pos + blob_len]
        idx_off = int(meta.get("index_arrays_offset", len(blob) - n_total * (1 + 8 + 4 + 4)))
        shared_blob = blob[:idx_off]
        ab = memoryview(blob)[idx_off:]
        p_z = 0
        p_o = p_z + n_total
        p_l = p_o + n_total * 8
        p_g = p_l + n_total * 4
        tile_zone = np.frombuffer(ab[p_z:p_o], dtype=np.uint8).copy()
        tile_offset = np.frombuffer(ab[p_o:p_l], dtype=np.uint64).copy()
        tile_length = np.frombuffer(ab[p_l:p_g], dtype=np.uint32).copy()
        tile_group = np.frombuffer(ab[p_g : p_g + n_total * 4], dtype=np.uint32).copy()

    zones = [
        ZoneInfo(
            zone_id=int(z["zone_id"]),
            name=str(z["name"]),
            offset=int(z["offset"]),
            length=int(z["length"]),
            n_tiles=int(z["n_tiles"]),
        )
        for z in meta["zones"]
    ]
    bands = [
        ChannelSpec(
            band_idx=int(b["band_idx"]),
            band_name=str(b["band_name"]),
            frame_id=str(b["frame_id"]),
            source_name=str(b.get("source_name", b["frame_id"])),
            dtype=np.dtype(b["dtype"]),
            codec_name=str(b["codec_name"]),
            codec_meta=dict(b["codec_meta"]),
            shared_blob_offset=int(b["shared_blob_offset"]),
            shared_blob_length=int(b["shared_blob_length"]),
            header_meta=str(b.get("header_meta", b.get("fits_header_str", ""))),
        )
        for b in meta["bands"]
    ]
    return ContainerIndex(
        path=p,
        magic=magic,
        version=int(version),
        shape=(int(meta["shape"][0]), int(meta["shape"][1])),
        tile_px=int(meta["tile_px"]),
        nb_y=nb_y,
        nb_x=nb_x,
        layout_name=str(meta["layout_name"]),
        zones=zones,
        layout_meta=dict(meta.get("layout_meta", {})),
        tile_zone=tile_zone,
        tile_offset=tile_offset,
        tile_length=tile_length,
        tile_group=tile_group,
        bands=bands,
        _shared_blob=shared_blob,
    )
