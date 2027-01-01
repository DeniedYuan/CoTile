"""Single-zone, 0%-redundancy multi-channel space-filling curve layouts for CoTile."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class MultiChannelLayout:
    layout_name: str
    tile_order: list[tuple[int, int]]  # (band_idx, spatial_tile_idx) in exact on-disk order
    tile_zones: np.ndarray             # uint8[n_bands * ipb]
    zone_names: dict[int, str]
    layout_meta: dict[str, Any]


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def xy2d_hilbert_vec(n: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized 2D->1D Hilbert curve index on an n x n (power-of-two) grid."""
    x = np.asarray(xs, dtype=np.int64).copy()
    y = np.asarray(ys, dtype=np.int64).copy()
    d = np.zeros_like(x)
    s = n >> 1
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += (s * s) * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        rot = ~ry
        flip = rot & rx
        x[flip] = (n - 1) - x[flip]
        y[flip] = (n - 1) - y[flip]
        tx = x[rot].copy()
        x[rot] = y[rot]
        y[rot] = tx
        s >>= 1
    return d


def xy2d_morton_vec(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized Z-order / Morton bit-interleaving."""
    x = np.asarray(xs, dtype=np.int64)
    y = np.asarray(ys, dtype=np.int64)
    d = np.zeros_like(x)
    for b in range(16):
        d |= ((x >> b) & 1) << (2 * b)
        d |= ((y >> b) & 1) << (2 * b + 1)
    return d


def _bundle_from_spatial_order(
    spatial_order: np.ndarray,
    n_bands: int,
    layout_name: str,
    layout_meta: dict[str, Any],
) -> MultiChannelLayout:
    ipb = int(spatial_order.size)
    tile_order = [(bi, int(sti)) for sti in spatial_order for bi in range(n_bands)]
    tile_zones = np.zeros(n_bands * ipb, dtype=np.uint8)
    return MultiChannelLayout(
        layout_name=layout_name,
        tile_order=tile_order,
        tile_zones=tile_zones,
        zone_names={0: "bundle"},
        layout_meta=layout_meta,
    )


def build_row_major_bundle(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    spatial_order = np.arange(nb_y * nb_x, dtype=np.int64)
    return _bundle_from_spatial_order(spatial_order, len(images), "row_major_bundle", {"tile_px": tile_px})


def build_morton_bundle(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    gy, gx = np.meshgrid(np.arange(nb_y, dtype=np.int64), np.arange(nb_x, dtype=np.int64), indexing="ij")
    keys = xy2d_morton_vec(gx.ravel(), gy.ravel())
    spatial_order = np.argsort(keys, kind="mergesort")
    return _bundle_from_spatial_order(spatial_order, len(images), "morton_bundle", {"tile_px": tile_px})


def build_hilbert_bundle(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    """Default CoTile layout: co-located multi-channel tiles ordered along a 2D Hilbert curve."""
    n_side = _next_pow2(max(nb_y, nb_x))
    gy, gx = np.meshgrid(np.arange(nb_y, dtype=np.int64), np.arange(nb_x, dtype=np.int64), indexing="ij")
    keys = xy2d_hilbert_vec(n_side, gx.ravel(), gy.ravel())
    spatial_order = np.argsort(keys, kind="mergesort")
    return _bundle_from_spatial_order(
        spatial_order, len(images), "hilbert_bundle", {"tile_px": tile_px, "hilbert_side": int(n_side)}
    )


def build_shifted_seam_hilbert_bundle(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    """Torus-shifted 2D Hilbert curve chosen to minimize high-signal tiles crossing the main seam."""
    n_side = _next_pow2(max(nb_y, nb_x))
    ref = np.asarray(images[0], dtype=np.float32)
    # Per-tile energy proxy (finite std)
    energy = np.zeros((nb_y, nb_x), dtype=np.float32)
    h, w = ref.shape
    for ty in range(nb_y):
        y0, y1 = ty * tile_px, min(h, (ty + 1) * tile_px)
        for tx in range(nb_x):
            x0, x1 = tx * tile_px, min(w, (tx + 1) * tile_px)
            p = ref[y0:y1, x0:x1]
            v = float(np.nanstd(p)) if np.isfinite(p).any() else 0.0
            energy[ty, tx] = v
    med = float(np.median(energy))
    mad = float(np.median(np.abs(energy - med))) + 1e-6
    hot = (energy > med + 3.0 * mad)

    gy, gx = np.meshgrid(np.arange(nb_y, dtype=np.int64), np.arange(nb_x, dtype=np.int64), indexing="ij")
    gy_f, gx_f = gy.ravel(), gx.ravel()
    shifts = [(0, 0), (0, n_side // 2), (n_side // 2, 0), (n_side // 2, n_side // 2)]
    best_shift = (0, 0)
    best_score = float("inf")
    best_order = None
    mid = n_side // 2
    for sy, sx in shifts:
        keys = xy2d_hilbert_vec(n_side, (gx_f + sx) % n_side, (gy_f + sy) % n_side)
        # Penalize hot tiles sitting right on the vertical/horizontal mid-seam of the shifted curve
        rx = (gx_f + sx) % n_side
        ry = (gy_f + sy) % n_side
        on_seam = ((rx == mid - 1) | (rx == mid) | (ry == mid - 1) | (ry == mid))
        score = float(np.sum(hot.ravel() & on_seam))
        if score < best_score:
            best_score = score
            best_shift = (int(sy), int(sx))
            best_order = np.argsort(keys, kind="mergesort")
    assert best_order is not None
    return _bundle_from_spatial_order(
        best_order,
        len(images),
        "shifted_seam_hilbert_bundle",
        {"tile_px": tile_px, "hilbert_side": int(n_side), "shift_yx": list(best_shift)},
    )


def build_band_separated_hilbert(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    """Per-channel 2D Hilbert order stored sequentially by channel (no cross-channel co-location)."""
    n_side = _next_pow2(max(nb_y, nb_x))
    gy, gx = np.meshgrid(np.arange(nb_y, dtype=np.int64), np.arange(nb_x, dtype=np.int64), indexing="ij")
    keys = xy2d_hilbert_vec(n_side, gx.ravel(), gy.ravel())
    spatial_order = np.argsort(keys, kind="mergesort")
    n_bands = len(images)
    ipb = int(spatial_order.size)
    tile_order = [(bi, int(sti)) for bi in range(n_bands) for sti in spatial_order]
    return MultiChannelLayout(
        layout_name="band_separated_hilbert",
        tile_order=tile_order,
        tile_zones=np.zeros(n_bands * ipb, dtype=np.uint8),
        zone_names={0: "band_sep_hilbert"},
        layout_meta={"tile_px": tile_px, "hilbert_side": int(n_side)},
    )


def build_band_separated_row_major(
    images: Sequence[np.ndarray],
    tile_px: int,
    nb_y: int,
    nb_x: int,
) -> MultiChannelLayout:
    """Per-channel row-major order stored sequentially by channel."""
    n_bands = len(images)
    ipb = nb_y * nb_x
    tile_order = [(bi, sti) for bi in range(n_bands) for sti in range(ipb)]
    return MultiChannelLayout(
        layout_name="band_separated_row_major",
        tile_order=tile_order,
        tile_zones=np.zeros(n_bands * ipb, dtype=np.uint8),
        zone_names={0: "band_sep_row_major"},
        layout_meta={"tile_px": tile_px},
    )


LAYOUT_REGISTRY: dict[str, Callable[[Sequence[np.ndarray], int, int, int], MultiChannelLayout]] = {
    "hilbert_bundle": build_hilbert_bundle,
    "shifted_seam_hilbert_bundle": build_shifted_seam_hilbert_bundle,
    "morton_bundle": build_morton_bundle,
    "row_major_bundle": build_row_major_bundle,
    "band_separated_hilbert": build_band_separated_hilbert,
    "band_separated_row_major": build_band_separated_row_major,
}
