"""ctypes bindings for libcotile_io.so (parallel batch pread + native C++ cutout stitcher)."""
from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_LIB: ctypes.CDLL | None = None
_TRIED = False


def _get_lib() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    so_path = Path(__file__).resolve().parents[2] / "native" / "build" / "libcotile_io.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.aco_pread_batch.argtypes = [
        c_i32_p, c_i64_p, c_i64_p, c_i64_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.aco_pread_batch.restype = ctypes.c_int32

    if hasattr(lib, "aco_stitch_batch"):
        lib.aco_stitch_batch.argtypes = [
            c_u64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            c_u64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.aco_stitch_batch.restype = ctypes.c_int32

    if hasattr(lib, "aco_stitch_slab_batch"):
        lib.aco_stitch_slab_batch.argtypes = [
            c_u64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            ctypes.c_void_p, c_i64_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.aco_stitch_slab_batch.restype = ctypes.c_int32

    _LIB = lib
    return _LIB


def native_io_available() -> bool:
    return _get_lib() is not None


def os_pread_exact(fd: int, length: int, offset: int) -> bytes:
    out = bytearray()
    rem = int(length)
    pos = int(offset)
    while rem > 0:
        chunk = os.pread(fd, rem, pos)
        if not chunk:
            raise EOFError(f"Short pread at offset={pos}, remaining={rem}")
        out.extend(chunk)
        rem -= len(chunk)
        pos += len(chunk)
    return bytes(out)


def pread_extents_batch(
    fds: np.ndarray,
    file_offsets: np.ndarray,
    lengths: np.ndarray,
    buf_offsets: np.ndarray | None = None,
    dst_u8: np.ndarray | None = None,
    *,
    qd: int = 16,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Read N `(fd, offset, length)` extents in parallel into one contiguous uint8 buffer.

    If `dst_u8` is provided (e.g. a zero-copy `MAP_SHARED` I/O slot view), bytes are read directly
    into `dst_u8[:total_bytes]`. Returns `(dst_slice, buf_offsets)`.
    """
    n = int(lengths.size)
    if n == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int64)

    fds_i32 = np.ascontiguousarray(fds, dtype=np.int32)
    offs_i64 = np.ascontiguousarray(file_offsets, dtype=np.int64)
    lens_i64 = np.ascontiguousarray(lengths, dtype=np.int64)
    if buf_offsets is None:
        bo = np.empty(n, dtype=np.int64)
        bo[0] = 0
        if n > 1:
            np.cumsum(lens_i64[:-1], out=bo[1:])
    else:
        bo = np.ascontiguousarray(buf_offsets, dtype=np.int64)

    total_bytes = int(bo[-1] + lens_i64[-1])
    if dst_u8 is not None and dst_u8.dtype == np.uint8 and dst_u8.flags["C_CONTIGUOUS"] and dst_u8.size >= total_bytes:
        dst = dst_u8[:total_bytes]
    else:
        dst = np.empty(total_bytes, dtype=np.uint8)

    lib = _get_lib() if use_native else None
    if lib is not None:
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        rc = int(lib.aco_pread_batch(
            fds_i32.ctypes.data_as(c_i32_p),
            offs_i64.ctypes.data_as(c_i64_p),
            lens_i64.ctypes.data_as(c_i64_p),
            bo.ctypes.data_as(c_i64_p),
            n,
            dst.ctypes.data,
            int(max(1, qd)),
        ))
        if rc != 0:
            raise OSError(f"aco_pread_batch failed rc={rc}")
        return dst, bo

    def _do_one(i: int) -> None:
        data = os_pread_exact(int(fds_i32[i]), int(lens_i64[i]), int(offs_i64[i]))
        b0 = int(bo[i])
        dst[b0 : b0 + len(data)] = np.frombuffer(data, dtype=np.uint8)

    nt = max(1, min(int(qd), n))
    if nt == 1:
        for i in range(n):
            _do_one(i)
    else:
        with ThreadPoolExecutor(max_workers=nt) as ex:
            list(ex.map(_do_one, range(n)))
    return dst, bo


def stitch_cutouts_native(
    tile_ptrs: np.ndarray,
    tile_y0: np.ndarray,
    tile_x0: np.ndarray,
    tile_h: np.ndarray,
    tile_w: np.ndarray,
    out_ptrs: np.ndarray,
    req_y0: np.ndarray,
    req_x0: np.ndarray,
    req_y1: np.ndarray,
    req_x1: np.ndarray,
    req_tile_starts: np.ndarray,
    req_tile_slots: np.ndarray,
    itemsize: int,
    do_byteswap: bool,
) -> bool:
    """Stitch decoded little-endian tiles into output cutout buffers in C++."""
    lib = _get_lib()
    if lib is None or not hasattr(lib, "aco_stitch_batch"):
        return False
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    rc = int(lib.aco_stitch_batch(
        np.ascontiguousarray(tile_ptrs, dtype=np.uint64).ctypes.data_as(c_u64_p),
        np.ascontiguousarray(tile_y0, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(tile_x0, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(tile_h, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(tile_w, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(out_ptrs, dtype=np.uint64).ctypes.data_as(c_u64_p),
        np.ascontiguousarray(req_y0, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(req_x0, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(req_y1, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(req_x1, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(req_tile_starts, dtype=np.int32).ctypes.data_as(c_i32_p),
        np.ascontiguousarray(req_tile_slots, dtype=np.int32).ctypes.data_as(c_i32_p),
        int(len(out_ptrs)),
        int(itemsize),
        1 if do_byteswap else 0,
    ))
    if rc != 0:
        raise RuntimeError(f"aco_stitch_batch failed rc={rc}")
    return True
