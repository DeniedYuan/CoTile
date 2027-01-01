"""Lossless tile codecs for CoTile: pcodec_shared (NaN-preserving), bshuf_zstd, and raw_le."""
from __future__ import annotations

import struct
import threading
from dataclasses import dataclass
from typing import Any

import bitshuffle
import numpy as np
import zstandard as zstd
from pcodec import ChunkConfig, PagingSpec
from pcodec import wrapped as pw

PCO_FILE_HDR = bytes(pw.FileCompressor().write_header())

_PCO_TYPE_MAP = {
    np.dtype("<f4"): (np.dtype("<f4"), "f32"),
    np.dtype("<i4"): (np.dtype("<i4"), "i32"),
    np.dtype("<u4"): (np.dtype("<u4"), "u32"),
    np.dtype("<i2"): (np.dtype("<i4"), "i32"),
    np.dtype("<u2"): (np.dtype("<u4"), "u32"),
}


@dataclass
class EncodedTiles:
    codec_name: str
    payloads: list[bytes]
    tile_groups: np.ndarray  # uint32[n_tiles]
    shared_blob: bytes
    codec_meta: dict[str, Any]


def _to_le(arr: np.ndarray) -> np.ndarray:
    le_dt = arr.dtype.newbyteorder("<")
    if arr.dtype != le_dt:
        return np.ascontiguousarray(arr.astype(le_dt))
    return np.ascontiguousarray(arr)


def _from_le(arr_le: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    if arr_le.dtype == orig_dtype:
        return np.ascontiguousarray(arr_le)
    return np.ascontiguousarray(arr_le.astype(orig_dtype))


def _extract_tile_views(image: np.ndarray, tile_px: int) -> tuple[list[np.ndarray], int, int]:
    h, w = image.shape
    nb_y = (h + tile_px - 1) // tile_px
    nb_x = (w + tile_px - 1) // tile_px
    tiles: list[np.ndarray] = []
    for ty in range(nb_y):
        y0 = ty * tile_px
        y1 = min(h, y0 + tile_px)
        for tx in range(nb_x):
            x0 = tx * tile_px
            x1 = min(w, x0 + tile_px)
            tiles.append(np.ascontiguousarray(image[y0:y1, x0:x1]))
    return tiles, nb_y, nb_x


def encode_raw_le(image: np.ndarray, tile_px: int) -> EncodedTiles:
    le_img = _to_le(image)
    tiles, nb_y, nb_x = _extract_tile_views(le_img, tile_px)
    n_tiles = nb_y * nb_x
    return EncodedTiles(
        codec_name="raw_le",
        payloads=[t.tobytes() for t in tiles],
        tile_groups=np.zeros(n_tiles, dtype=np.uint32),
        shared_blob=b"",
        codec_meta={"le_dtype": str(le_img.dtype)},
    )


def _decode_raw_le_tile(
    payload: bytes,
    _group_id: int,
    tile_shape: tuple[int, int],
    orig_dtype: np.dtype,
    _state: Any,
    codec_meta: dict[str, Any],
) -> np.ndarray:
    le_dt = np.dtype(codec_meta["le_dtype"])
    arr = np.frombuffer(payload, dtype=le_dt).reshape(tile_shape)
    return _from_le(arr, orig_dtype)


def encode_bshuf_zstd(image: np.ndarray, tile_px: int, *, level: int = 3, train_dict: bool = True) -> EncodedTiles:
    le_img = _to_le(image)
    tiles, nb_y, nb_x = _extract_tile_views(le_img, tile_px)
    n_tiles = nb_y * nb_x
    shuffled = [bitshuffle.bitshuffle(t).tobytes() for t in tiles]

    dict_bytes = b""
    if train_dict and n_tiles >= 16:
        step = max(1, n_tiles // 96)
        full_sz = tile_px * tile_px * le_img.dtype.itemsize
        samples = [shuffled[i] for i in range(0, n_tiles, step) if len(shuffled[i]) == full_sz][:96]
        if len(samples) >= 8:
            try:
                dict_bytes = zstd.train_dictionary(16384, samples).as_bytes()
            except Exception:
                dict_bytes = b""

    if dict_bytes:
        cctx = zstd.ZstdCompressor(
            level=level,
            dict_data=zstd.ZstdCompressionDict(dict_bytes),
            write_content_size=False,
            write_dict_id=False,
        )
    else:
        cctx = zstd.ZstdCompressor(level=level, write_content_size=False)

    return EncodedTiles(
        codec_name="bshuf_zstd",
        payloads=[cctx.compress(b) for b in shuffled],
        tile_groups=np.zeros(n_tiles, dtype=np.uint32),
        shared_blob=dict_bytes,
        codec_meta={"level": int(level), "has_dict": bool(dict_bytes), "le_dtype": str(le_img.dtype)},
    )


def _prepare_bshuf_zstd_decoder(shared_blob: bytes, _codec_meta: dict[str, Any]) -> Any:
    dict_obj = zstd.ZstdCompressionDict(shared_blob) if shared_blob else None
    return {"dict": dict_obj, "local": threading.local()}


def _decode_bshuf_zstd_tile(
    payload: bytes,
    _group_id: int,
    tile_shape: tuple[int, int],
    orig_dtype: np.dtype,
    decoder_state: Any,
    codec_meta: dict[str, Any],
) -> np.ndarray:
    le_dt = np.dtype(codec_meta["le_dtype"])
    raw_len = tile_shape[0] * tile_shape[1] * le_dt.itemsize
    loc = decoder_state["local"]
    dctx = getattr(loc, "dctx", None)
    if dctx is None:
        dctx = (
            zstd.ZstdDecompressor(dict_data=decoder_state["dict"])
            if decoder_state["dict"] is not None
            else zstd.ZstdDecompressor()
        )
        loc.dctx = dctx
    shuf = dctx.decompress(payload, max_output_size=raw_len)
    arr_le = bitshuffle.bitunshuffle(np.frombuffer(shuf, dtype=le_dt).reshape(tile_shape))
    return _from_le(arr_le, orig_dtype)


def encode_pcodec_shared(
    image: np.ndarray,
    tile_px: int,
    *,
    group_tiles: int = 64,
) -> EncodedTiles:
    """Lossless Pcodec with shared per-super-tile ChunkMeta.

    Verified bit-exact on quiet/signaling NaNs, -0.0, ±Inf, and subnormals for float32.
    Falls back cleanly to `bshuf_zstd` only for unsupported dtypes such as `uint8`.
    """
    le_img = _to_le(image)
    if le_img.dtype not in _PCO_TYPE_MAP:
        return encode_bshuf_zstd(image, tile_px, level=3, train_dict=True)

    pco_dt, pco_type_str = _PCO_TYPE_MAP[le_img.dtype]
    tiles, nb_y, nb_x = _extract_tile_views(le_img, tile_px)
    n_tiles = nb_y * nb_x

    fc = pw.FileCompressor()
    payloads: list[bytes] = [b""] * n_tiles
    tile_groups = np.zeros(n_tiles, dtype=np.uint32)
    metas: list[bytes] = []

    block_side = max(1, int(round(group_tiles ** 0.5)))
    gid = 0
    for by0 in range(0, nb_y, block_side):
        for bx0 in range(0, nb_x, block_side):
            idxs = [
                ty * nb_x + tx
                for ty in range(by0, min(nb_y, by0 + block_side))
                for tx in range(bx0, min(nb_x, bx0 + block_side))
            ]
            sizes = [int(tiles[i].size) for i in idxs]
            flat = np.concatenate([np.ascontiguousarray(tiles[i].ravel(), dtype=pco_dt) for i in idxs])
            cc = fc.chunk_compressor(flat, ChunkConfig(paging_spec=PagingSpec.exact_page_sizes(sizes)))
            metas.append(bytes(cc.write_meta()))
            for local_i, tidx in enumerate(idxs):
                payloads[tidx] = bytes(cc.write_page(local_i))
                tile_groups[tidx] = gid
            gid += 1

    hdr = struct.pack(f"<{1 + len(metas)}I", len(metas), *(len(m) for m in metas))
    shared_blob = hdr + b"".join(metas)
    return EncodedTiles(
        codec_name="pcodec_shared",
        payloads=payloads,
        tile_groups=tile_groups,
        shared_blob=shared_blob,
        codec_meta={
            "pco_dtype": str(pco_dt),
            "pco_type_str": pco_type_str,
            "le_dtype": str(le_img.dtype),
            "n_groups": len(metas),
        },
    )


def _prepare_pcodec_shared_decoder(shared_blob: bytes, codec_meta: dict[str, Any]) -> Any:
    n_metas = struct.unpack_from("<I", shared_blob, 0)[0]
    lens = struct.unpack_from(f"<{n_metas}I", shared_blob, 4)
    pos = 4 + 4 * n_metas
    metas = []
    for ln in lens:
        metas.append(shared_blob[pos : pos + ln])
        pos += ln
    return {
        "metas": metas,
        "pco_dt": np.dtype(codec_meta["pco_dtype"]),
        "pco_type_str": str(codec_meta["pco_type_str"]),
        "local": threading.local(),
    }


def _decode_pcodec_shared_tile(
    payload: bytes,
    group_id: int,
    tile_shape: tuple[int, int],
    orig_dtype: np.dtype,
    decoder_state: Any,
    codec_meta: dict[str, Any],
) -> np.ndarray:
    loc = decoder_state["local"]
    cache = getattr(loc, "cache", None)
    if cache is None:
        fd, _ = pw.FileDecompressor.new(PCO_FILE_HDR)
        loc.fd = fd
        cache = {}
        loc.cache = cache
    cd = cache.get(group_id)
    if cd is None:
        cd, _ = loc.fd.chunk_decompressor(decoder_state["metas"][group_id], decoder_state["pco_type_str"])
        cache[group_id] = cd
    n_el = tile_shape[0] * tile_shape[1]
    buf = np.empty(n_el, dtype=decoder_state["pco_dt"])
    cd.read_page_into(payload, n_el, buf)
    le_dt = np.dtype(codec_meta["le_dtype"])
    arr_le = buf.astype(le_dt, copy=False).reshape(tile_shape)
    return _from_le(arr_le, orig_dtype)


def encode_pcodec_inline(image: np.ndarray, tile_px: int) -> EncodedTiles:
    """Per-tile standalone Pcodec encoding with inline ChunkMeta (no shared footer blob)."""
    le_img = _to_le(image)
    if le_img.dtype not in _PCO_TYPE_MAP:
        return encode_bshuf_zstd(image, tile_px, level=3, train_dict=False)

    pco_dt, pco_type_str = _PCO_TYPE_MAP[le_img.dtype]
    tiles, nb_y, nb_x = _extract_tile_views(le_img, tile_px)
    n_tiles = nb_y * nb_x
    fc = pw.FileCompressor()
    payloads: list[bytes] = []
    for t in tiles:
        flat = np.ascontiguousarray(t.ravel(), dtype=pco_dt)
        cc = fc.chunk_compressor(flat, ChunkConfig(paging_spec=PagingSpec.exact_page_sizes([int(flat.size)])))
        meta_b = bytes(cc.write_meta())
        page_b = bytes(cc.write_page(0))
        payloads.append(struct.pack("<H", len(meta_b)) + meta_b + page_b)
    return EncodedTiles(
        codec_name="pcodec_inline",
        payloads=payloads,
        tile_groups=np.zeros(n_tiles, dtype=np.uint32),
        shared_blob=b"",
        codec_meta={
            "pco_dtype": str(pco_dt),
            "pco_type_str": pco_type_str,
            "le_dtype": str(le_img.dtype),
        },
    )


def _prepare_pcodec_inline_decoder(_shared_blob: bytes, codec_meta: dict[str, Any]) -> Any:
    return {
        "pco_dt": np.dtype(codec_meta["pco_dtype"]),
        "pco_type_str": str(codec_meta["pco_type_str"]),
        "local": threading.local(),
    }


def _decode_pcodec_inline_tile(
    payload: bytes,
    _group_id: int,
    tile_shape: tuple[int, int],
    orig_dtype: np.dtype,
    decoder_state: Any,
    codec_meta: dict[str, Any],
) -> np.ndarray:
    loc = decoder_state["local"]
    fd = getattr(loc, "fd", None)
    if fd is None:
        fd, _ = pw.FileDecompressor.new(PCO_FILE_HDR)
        loc.fd = fd
    mlen = struct.unpack_from("<H", payload, 0)[0]
    meta_b = payload[2 : 2 + mlen]
    page_b = payload[2 + mlen :]
    cd, _ = fd.chunk_decompressor(meta_b, decoder_state["pco_type_str"])
    n_el = tile_shape[0] * tile_shape[1]
    buf = np.empty(n_el, dtype=decoder_state["pco_dt"])
    cd.read_page_into(page_b, n_el, buf)
    le_dt = np.dtype(codec_meta["le_dtype"])
    arr_le = buf.astype(le_dt, copy=False).reshape(tile_shape)
    return _from_le(arr_le, orig_dtype)


ENCODERS = {
    "pcodec_shared": encode_pcodec_shared,
    "pcodec_inline": encode_pcodec_inline,
    "bshuf_zstd": encode_bshuf_zstd,
    "raw_le": encode_raw_le,
}

DECODERS = {
    "pcodec_shared": (_prepare_pcodec_shared_decoder, _decode_pcodec_shared_tile),
    "pcodec_inline": (_prepare_pcodec_inline_decoder, _decode_pcodec_inline_tile),
    "bshuf_zstd": (_prepare_bshuf_zstd_decoder, _decode_bshuf_zstd_tile),
    "raw_le": (lambda _b, _m: None, _decode_raw_le_tile),
}


DEFAULT_GROUP_TILES_CANDIDATES: tuple[int, ...] = (1, 4, 16, 64, 256, 1024)
DEFAULT_GROUP_TILES_SAMPLE_RATIO: float = 0.10
DEFAULT_GROUP_TILES_META_CAP: float = 0.08


def auto_select_group_tiles(
    images: list[np.ndarray] | tuple[np.ndarray, ...],
    tile_px: int = 32,
    *,
    candidates: tuple[int, ...] = DEFAULT_GROUP_TILES_CANDIDATES,
    sample_ratio: float = DEFAULT_GROUP_TILES_SAMPLE_RATIO,
    meta_cap: float = DEFAULT_GROUP_TILES_META_CAP,
    seed: int = 20261230,
) -> tuple[int, dict[str, Any]]:
    """Select `pcodec_shared` `group_tiles` by deterministic sampling of all bands/slices."""
    import math

    n_total = len(images)
    if n_total == 0:
        return 64, {
            "n_total": 0, "n_sampled": 0, "sample_ratio": sample_ratio,
            "meta_cap": meta_cap, "chosen": 64, "fallback_used": True, "candidates": {},
        }
    cand_list = [int(g) for g in candidates]
    if sample_ratio >= 1.0 or n_total == 1:
        sample_idxs = list(range(n_total))
    else:
        k = max(1, min(n_total, int(math.ceil(n_total * sample_ratio))))
        rng = np.random.default_rng(seed)
        sample_idxs = sorted(int(i) for i in rng.choice(n_total, size=k, replace=False))

    stats: dict[int, dict[str, float]] = {}
    for g in cand_list:
        raw_sum = payload_sum = meta_sum = 0
        for idx in sample_idxs:
            img = images[idx]
            enc = encode_pcodec_shared(img, tile_px, group_tiles=g)
            raw_sum += int(img.nbytes)
            payload_sum += sum(len(p) for p in enc.payloads)
            meta_sum += len(enc.shared_blob)
        tot_sum = payload_sum + meta_sum
        stats[g] = {
            "raw_bytes": float(raw_sum),
            "payload_bytes": float(payload_sum),
            "meta_bytes": float(meta_sum),
            "total_bytes": float(tot_sum),
            "cr": float(raw_sum) / float(max(1, tot_sum)),
            "meta_pct": 100.0 * float(meta_sum) / float(max(1, tot_sum)),
        }
    eligible = [g for g in cand_list if (stats[g]["meta_bytes"] / max(1.0, stats[g]["total_bytes"])) <= meta_cap]
    fallback_used = False
    if not eligible:
        eligible = cand_list
        fallback_used = True
    chosen = max(eligible, key=lambda g: stats[g]["cr"])
    return int(chosen), {
        "n_total": n_total,
        "n_sampled": len(sample_idxs),
        "sample_ratio": float(sample_ratio),
        "meta_cap": float(meta_cap),
        "chosen": int(chosen),
        "fallback_used": fallback_used,
        "candidates": {str(g): stats[g] for g in cand_list},
    }


def encode_array(image: np.ndarray, tile_px: int, codec: str = "auto", *, group_tiles: int = 64) -> EncodedTiles:
    if codec == "auto":
        le_dt = image.dtype.newbyteorder("<")
        codec = "pcodec_shared" if le_dt in _PCO_TYPE_MAP else "bshuf_zstd"
    if codec not in ENCODERS:
        raise ValueError(f"Unknown codec {codec!r}; expected one of {sorted(ENCODERS)}")
    if codec == "pcodec_shared":
        return encode_pcodec_shared(image, tile_px, group_tiles=group_tiles)
    return ENCODERS[codec](image, tile_px)


def prepare_decoder(codec_name: str, shared_blob: bytes, codec_meta: dict[str, Any]) -> Any:
    return DECODERS[codec_name][0](shared_blob, codec_meta)


def decode_tile(
    codec_name: str,
    payload: bytes,
    group_id: int,
    tile_shape: tuple[int, int],
    orig_dtype: np.dtype,
    decoder_state: Any,
    codec_meta: dict[str, Any],
) -> np.ndarray:
    return DECODERS[codec_name][1](payload, group_id, tile_shape, orig_dtype, decoder_state, codec_meta)
