"""GIL-free multi-process shared-memory batch tile decoder (MAP_SHARED + C++17 atomic work-stealing).

Implements Section 3.5 of the CoTile paper:
  - Configurable anonymous MAP_SHARED slab (default 1,568 MiB: 16 MiB meta/control, 16 MiB descriptor
    table up to 599,186 tiles, two 512 MiB double-buffer I/O slots S0/S1, and a 512 MiB output arena;
    override slot/arena size via COTILE_SHM_SLOT_MIB for smaller-RAM hosts).
  - Persistent forked C++17 workers (`_cotile_pco_fast`) claiming 32-tile micro-batches via an atomic
    cursor, spinning briefly before futex sleep, with per-worker 4,096-entry FIFO ChunkDecompressor cache.
  - Physical-core topology discovery to avoid SMT sibling collisions across workers.
"""
from __future__ import annotations

import atexit
import mmap
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pcodec.wrapped as pw

from .codecs import PCO_FILE_HDR

try:
    from . import _cotile_pco_fast as _pco_fast
except ImportError:
    _pco_fast = None  # type: ignore[assignment]


def _resolve_slot_bytes() -> int:
    raw = os.environ.get("COTILE_SHM_SLOT_MIB", "").strip()
    if raw:
        mib = max(8, int(raw))
        return mib * 1024 * 1024
    return 512 * 1024 * 1024


META_OFF = 0
META_CAP = 16 * 1024 * 1024
CTRL_SIZE = 64 * 1024
CTRL_OFF = META_CAP - CTRL_SIZE
META_BLOB_CAP = CTRL_OFF
DESC_OFF = 16 * 1024 * 1024
DESC_CAP = 16 * 1024 * 1024
MAX_TILES_PER_WAVE = DESC_CAP // (7 * 4)  # 599,186 descriptors
IO_SLOT_CAPS = _resolve_slot_bytes()
IO_SLOT0_OFF = 32 * 1024 * 1024
IO_SLOT1_OFF = IO_SLOT0_OFF + IO_SLOT_CAPS
OUT_ARENA_OFF = IO_SLOT1_OFF + IO_SLOT_CAPS
OUT_ARENA_CAP = IO_SLOT_CAPS
TOTAL_SLAB_BYTES = OUT_ARENA_OFF + OUT_ARENA_CAP  # Default: 1,568 MiB

CMD_REGISTER_PCO = 1
CMD_DECODE_BATCH = 2
CMD_REGISTER_ZSTD = 3
CMD_CLEAR_STATES = 4
CMD_SHUTDOWN = 9
_CMD_STRUCT = struct.Struct("<iiii")
_ACK_STRUCT = struct.Struct("<i")

_DTYPE_TABLE: dict[int, tuple[str, np.dtype, np.dtype]] = {
    0: ("f32", np.dtype("<f4"), np.dtype("<f4")),
    1: ("i32", np.dtype("<i4"), np.dtype("<i4")),
    2: ("u32", np.dtype("<u4"), np.dtype("<u4")),
    3: ("i32", np.dtype("<i4"), np.dtype("<i2")),
    4: ("u32", np.dtype("<u4"), np.dtype("<u2")),
    5: ("raw", np.dtype("<u2"), np.dtype("<u2")),
    6: ("raw", np.dtype("<u4"), np.dtype("<u4")),
    7: ("bshuf_zstd", np.dtype("<u1"), np.dtype("<u1")),
    8: ("bshuf_zstd", np.dtype("<u2"), np.dtype("<u2")),
    9: ("bshuf_zstd", np.dtype("<u4"), np.dtype("<u4")),
    10: ("pco_inline_f32", np.dtype("<f4"), np.dtype("<f4")),
    11: ("pco_inline_i32", np.dtype("<i4"), np.dtype("<i4")),
    12: ("pco_inline_u32", np.dtype("<u4"), np.dtype("<u4")),
    13: ("pco_inline_i32", np.dtype("<i4"), np.dtype("<i2")),
    14: ("pco_inline_u32", np.dtype("<u4"), np.dtype("<u2")),
}


def native_decode_available() -> bool:
    return _pco_fast is not None


def dtype_code_for_codec(codec_name: str, codec_meta: dict[str, Any]) -> int | None:
    """Map `(codec_name, codec_meta)` to the native worker `dt_code` (0..14)."""
    le_dt = np.dtype(codec_meta["le_dtype"])
    if codec_name == "raw_le":
        return 5 if le_dt.itemsize == 2 else (6 if le_dt.itemsize == 4 else None)
    if codec_name == "bshuf_zstd":
        if le_dt.itemsize == 1:
            return 7
        if le_dt.itemsize == 2:
            return 8
        if le_dt.itemsize == 4:
            return 9
        return None
    if codec_name not in ("pcodec_shared", "pcodec_inline"):
        return None
    base = 10 if codec_name == "pcodec_inline" else 0
    tstr = str(codec_meta.get("pco_type_str", ""))
    if tstr == "f32" and le_dt == np.dtype("<f4"):
        return base + 0
    if tstr == "i32" and le_dt == np.dtype("<i4"):
        return base + 1
    if tstr == "u32" and le_dt == np.dtype("<u4"):
        return base + 2
    if tstr == "i32" and le_dt == np.dtype("<i2"):
        return base + 3
    if tstr == "u32" and le_dt == np.dtype("<u2"):
        return base + 4
    return None


def _parse_cpu_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _read_proc_stat_cpu_jiffies() -> dict[int, tuple[int, int]]:
    res: dict[int, tuple[int, int]] = {}
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("cpu") or line.startswith("cpu "):
                    continue
                parts = line.split()
                cid = int(parts[0][3:])
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                tot = sum(vals)
                res[cid] = (tot - idle, tot)
    except Exception:
        pass
    return res


def select_distinct_physical_cpus(n_workers: int) -> list[int]:
    """Spread workers across distinct idle physical cores first to avoid SMT sibling collisions."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except Exception:
        allowed = list(range(os.cpu_count() or 16))
    if not allowed:
        return [-1] * n_workers
    allowed_set = set(allowed)

    phys_groups: dict[int, list[int]] = {}
    for c in allowed:
        sib_path = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        if sib_path.exists():
            try:
                sibs = [s for s in _parse_cpu_list(sib_path.read_text(encoding="utf-8")) if s in allowed_set]
                if sibs:
                    key = min(sibs)
                    if key not in phys_groups:
                        phys_groups[key] = sorted(sibs)
                    continue
            except Exception:
                pass
        phys_groups.setdefault(c, [c])

    s0 = _read_proc_stat_cpu_jiffies()
    if s0:
        time.sleep(0.012)
        s1 = _read_proc_stat_cpu_jiffies()
    else:
        s1 = {}

    scored_cores: list[tuple[float, int, list[int]]] = []
    for key, sibs in phys_groups.items():
        busy_sum = 0.0
        for c in sibs:
            b0, t0 = s0.get(c, (0, 0))
            b1, t1 = s1.get(c, (0, 0))
            dt = max(1, t1 - t0)
            busy_sum += max(0, b1 - b0) / dt
        scored_cores.append((busy_sum, key, sibs))

    scored_cores.sort(key=lambda x: (round(x[0], 2), x[1]))

    chosen: list[int] = []
    for _busy, _key, sibs in scored_cores:
        chosen.append(sibs[0])
        if len(chosen) >= n_workers:
            return chosen
    for _busy, _key, sibs in scored_cores:
        for s in sibs[1:]:
            chosen.append(s)
            if len(chosen) >= n_workers:
                return chosen
    while len(chosen) < n_workers:
        chosen.append(-1)
    return chosen


def _read_exact_pipe(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _worker_loop_py_fallback(worker_id: int, cmd_r: int, ack_w: int, mm: mmap.mmap, cpu_pin: int) -> None:
    if cpu_pin >= 0:
        try:
            os.sched_setaffinity(0, {cpu_pin})
        except Exception:
            pass
    shm_u8 = np.frombuffer(mm, dtype=np.uint8)
    desc_arr = np.ndarray((MAX_TILES_PER_WAVE, 7), dtype=np.int32, buffer=mm, offset=DESC_OFF)
    states: dict[int, Any] = {}

    while True:
        raw = _read_exact_pipe(cmd_r, _CMD_STRUCT.size)
        if not raw:
            break
        cmd, a0, a1, a2 = _CMD_STRUCT.unpack(raw)
        if cmd == CMD_SHUTDOWN:
            break
        if cmd == CMD_REGISTER_PCO:
            state_id, blob_len = a0, a1
            blob = bytes(shm_u8[META_OFF : META_OFF + blob_len])
            n_metas = struct.unpack_from("<I", blob, 0)[0]
            lens = struct.unpack_from(f"<{n_metas}I", blob, 4)
            pos = 4 + 4 * n_metas
            metas = []
            for ln in lens:
                metas.append(blob[pos : pos + ln])
                pos += ln
            fd, _ = pw.FileDecompressor.new(PCO_FILE_HDR)
            states[state_id] = ("pco", fd, metas, {})
            os.write(ack_w, _ACK_STRUCT.pack(0))
            continue

        if cmd == CMD_REGISTER_ZSTD:
            import zstandard as zstd
            state_id, blob_len = a0, a1
            if blob_len > 0:
                blob = bytes(shm_u8[META_OFF : META_OFF + blob_len])
                dctx = zstd.ZstdDecompressor(dict_data=zstd.ZstdCompressionDict(blob))
            else:
                dctx = zstd.ZstdDecompressor()
            states[state_id] = ("zstd", dctx)
            os.write(ack_w, _ACK_STRUCT.pack(0))
            continue

        if cmd == CMD_CLEAR_STATES:
            state_id = a0
            if state_id <= 0:
                states.clear()
            else:
                states.pop(state_id, None)
            os.write(ack_w, _ACK_STRUCT.pack(0))
            continue

        if cmd == CMD_DECODE_BATCH:
            n_tiles = a0
            active_w = max(1, a1)
            if worker_id >= active_w:
                os.write(ack_w, _ACK_STRUCT.pack(0))
                continue
            start = (n_tiles * worker_id) // active_w
            end = (n_tiles * (worker_id + 1)) // active_w
            rc = 0
            try:
                if start < end:
                    sub = desc_arr[start:end]
                    mv_shm = memoryview(shm_u8)
                    for row in sub:
                        sid, gid, c_off, c_len, o_off, n_el, dt_code = (
                            int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5]), int(row[6])
                        )
                        tstr, pco_dt, le_dt = _DTYPE_TABLE[dt_code]
                        if tstr == "raw":
                            shm_u8[o_off : o_off + c_len] = shm_u8[c_off : c_off + c_len]
                            continue
                        if tstr == "bshuf_zstd":
                            import bitshuffle
                            import zstandard as zstd
                            st_entry = states.get(sid)
                            dctx = st_entry[1] if (st_entry and st_entry[0] == "zstd") else zstd.ZstdDecompressor()
                            raw_len = n_el * pco_dt.itemsize
                            shuf = dctx.decompress(bytes(mv_shm[c_off : c_off + c_len]), max_output_size=raw_len)
                            unshuf = bitshuffle.bitunshuffle(np.frombuffer(shuf, dtype=pco_dt))
                            shm_u8[o_off : o_off + raw_len] = unshuf.view(np.uint8)
                            continue
                        if tstr.startswith("pco_inline_"):
                            pco_tstr = tstr[len("pco_inline_"):]
                            meta_len = struct.unpack_from("<H", mv_shm, c_off)[0]
                            meta_b = bytes(mv_shm[c_off + 2 : c_off + 2 + meta_len])
                            page_b = bytes(mv_shm[c_off + 2 + meta_len : c_off + c_len])
                            fd_loc, _ = pw.FileDecompressor.new(PCO_FILE_HDR)
                            cd, _ = fd_loc.chunk_decompressor(meta_b, pco_tstr)
                            if pco_dt == le_dt:
                                dst = shm_u8[o_off : o_off + n_el * 4].view(pco_dt)
                                cd.read_page_into(page_b, n_el, dst)
                            else:
                                tmp = np.empty(n_el, dtype=pco_dt)
                                cd.read_page_into(page_b, n_el, tmp)
                                shm_u8[o_off : o_off + n_el * 2].view(le_dt)[:] = tmp
                            continue
                        _tag, fd, metas, cd_cache = states[sid]
                        cd = cd_cache.get(gid)
                        if cd is None:
                            cd, _ = fd.chunk_decompressor(metas[gid], tstr)
                            cd_cache[gid] = cd
                        payload = bytes(mv_shm[c_off : c_off + c_len])
                        if pco_dt == le_dt:
                            dst = shm_u8[o_off : o_off + n_el * 4].view(pco_dt)
                            cd.read_page_into(payload, n_el, dst)
                        else:
                            tmp = np.empty(n_el, dtype=pco_dt)
                            cd.read_page_into(payload, n_el, tmp)
                            shm_u8[o_off : o_off + n_el * 2].view(le_dt)[:] = tmp
            except Exception:
                import traceback
                traceback.print_exc()
                rc = -1
            os.write(ack_w, _ACK_STRUCT.pack(rc))


class SharedMemoryDecodePool:
    """Persistent forked worker pool backed by one anonymous MAP_SHARED double-buffered slab."""

    def __init__(self, max_workers: int = 16, slot_bytes: int | None = None):
        self.owner_pid = os.getpid()
        self.max_workers = max(1, int(max_workers))
        self.use_native_worker = _pco_fast is not None

        self.slot_bytes = int(slot_bytes) if slot_bytes is not None else IO_SLOT_CAPS
        self.io_slot0_off = IO_SLOT0_OFF
        self.io_slot1_off = self.io_slot0_off + self.slot_bytes
        self.out_arena_off = self.io_slot1_off + self.slot_bytes
        self.out_arena_cap = self.slot_bytes
        self.total_slab_bytes = self.out_arena_off + self.out_arena_cap

        self.mm = mmap.mmap(
            -1,
            self.total_slab_bytes,
            flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.shm_u8 = np.frombuffer(self.mm, dtype=np.uint8)
        self.shm_base_ptr = int(self.shm_u8.ctypes.data)
        self.desc_arr = np.ndarray((MAX_TILES_PER_WAVE, 7), dtype=np.int32, buffer=self.mm, offset=DESC_OFF)
        self.lock = threading.Lock()
        self._registered_ids: set[int] = set()
        self._next_state_id = 1
        self._blob_key_to_id: dict[Any, int] = {}
        self._id_to_blob_key: dict[int, Any] = {}
        self._id_refcount: dict[int, int] = {}
        self.worker_cpus = select_distinct_physical_cpus(self.max_workers)

        if self.use_native_worker:
            _pco_fast.init_shm_arena(self.shm_base_ptr, self.total_slab_bytes, CTRL_OFF, self.max_workers)

        self._workers: list[tuple[int, int, int]] = []
        for wid in range(self.max_workers):
            cpu_pin = self.worker_cpus[wid]
            if self.use_native_worker:
                pid = os.fork()
                if pid == 0:
                    try:
                        _pco_fast.worker_event_loop(
                            wid,
                            cpu_pin,
                            self.shm_base_ptr,
                            META_OFF,
                            CTRL_OFF,
                            DESC_OFF,
                            pw,
                            PCO_FILE_HDR,
                        )
                    finally:
                        os._exit(0)
                else:
                    self._workers.append((pid, -1, -1))
            else:
                cmd_r, cmd_w = os.pipe()
                ack_r, ack_w = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(cmd_w)
                    os.close(ack_r)
                    for _p, cw, ar in self._workers:
                        try:
                            os.close(cw)
                            os.close(ar)
                        except OSError:
                            pass
                    try:
                        _worker_loop_py_fallback(wid, cmd_r, ack_w, self.mm, cpu_pin)
                    finally:
                        try:
                            os.close(cmd_r)
                            os.close(ack_w)
                        except OSError:
                            pass
                        os._exit(0)
                else:
                    os.close(cmd_r)
                    os.close(ack_w)
                    self._workers.append((pid, cmd_w, ack_r))

    def io_slot_view(self, slot_idx: int) -> tuple[np.ndarray, int]:
        """Return `(uint8 view of I/O double-buffer slot 0 or 1, byte offset in shm)`."""
        off = self.io_slot0_off if (slot_idx & 1) == 0 else self.io_slot1_off
        return self.shm_u8[off : off + self.slot_bytes], off

    def ensure_codec_registered(self, codec_name: str, state_key: Any, shared_blob: bytes) -> int:
        if codec_name == "bshuf_zstd":
            return self.ensure_zstd_registered(state_key, shared_blob)
        if codec_name == "pcodec_shared":
            return self.ensure_pco_registered(state_key, shared_blob)
        return 0

    def ensure_zstd_registered(self, state_key: Any, shared_blob: bytes) -> int:
        sid = self._blob_key_to_id.get(state_key)
        if sid is not None:
            if sid > 0:
                self._id_refcount[sid] = self._id_refcount.get(sid, 0) + 1
            return sid
        blen = len(shared_blob) if shared_blob else 0
        if blen > META_BLOB_CAP:
            raise ValueError(f"shared_blob ({blen} B) exceeds META_BLOB_CAP ({META_BLOB_CAP} B)")
        sid = self._next_state_id
        self._next_state_id += 1
        if blen > 0:
            self.shm_u8[META_OFF : META_OFF + blen] = np.frombuffer(shared_blob, dtype=np.uint8)
        self._broadcast_cmd(CMD_REGISTER_ZSTD, sid, blen, 0)
        self._blob_key_to_id[state_key] = sid
        self._id_to_blob_key[sid] = state_key
        self._id_refcount[sid] = 1
        self._registered_ids.add(sid)
        return sid

    def ensure_pco_registered(self, state_key: Any, shared_blob: bytes) -> int:
        sid = self._blob_key_to_id.get(state_key)
        if sid is not None:
            if sid > 0:
                self._id_refcount[sid] = self._id_refcount.get(sid, 0) + 1
            return sid
        if not shared_blob:
            self._blob_key_to_id[state_key] = 0
            return 0
        blen = len(shared_blob)
        if blen > META_BLOB_CAP:
            raise ValueError(f"shared_blob ({blen} B) exceeds META_BLOB_CAP ({META_BLOB_CAP} B)")
        sid = self._next_state_id
        self._next_state_id += 1
        self.shm_u8[META_OFF : META_OFF + blen] = np.frombuffer(shared_blob, dtype=np.uint8)
        self._broadcast_cmd(CMD_REGISTER_PCO, sid, blen, 0)
        self._blob_key_to_id[state_key] = sid
        self._id_to_blob_key[sid] = state_key
        self._id_refcount[sid] = 1
        self._registered_ids.add(sid)
        return sid

    def _broadcast_cmd(self, cmd: int, a0: int, a1: int, a2: int) -> None:
        if self.use_native_worker:
            _pco_fast.dispatch_and_wait(self.shm_base_ptr, CTRL_OFF, int(cmd), int(a0), int(a1), int(a2))
        else:
            pkt = _CMD_STRUCT.pack(int(cmd), int(a0), int(a1), int(a2))
            for _pid, cw, _ar in self._workers:
                os.write(cw, pkt)
            for _pid, _cw, ar in self._workers:
                ack = _read_exact_pipe(ar, _ACK_STRUCT.size)
                if not ack or _ACK_STRUCT.unpack(ack)[0] != 0:
                    raise RuntimeError(f"Worker failed during cmd={cmd}")

    def clear_all_states(self) -> None:
        if not self._workers:
            return
        self._broadcast_cmd(CMD_CLEAR_STATES, 0, 1, 0)
        self._blob_key_to_id.clear()
        self._id_to_blob_key.clear()
        self._id_refcount.clear()
        self._registered_ids.clear()
        self._next_state_id = 1

    def decode_wave_in_shm(self, n_tiles: int, n_threads: int) -> None:
        """Dispatch `n_tiles` populated in `self.desc_arr[:n_tiles]` across `active_w` workers."""
        if n_tiles <= 0:
            return
        active_w = max(1, min(int(n_threads), self.max_workers, (n_tiles + 15) // 16))
        if self.use_native_worker:
            _pco_fast.dispatch_and_wait(self.shm_base_ptr, CTRL_OFF, CMD_DECODE_BATCH, int(n_tiles), int(active_w), 0)
        else:
            pkt = _CMD_STRUCT.pack(CMD_DECODE_BATCH, int(n_tiles), int(active_w), 0)
            for wid in range(active_w):
                os.write(self._workers[wid][1], pkt)
            for wid in range(active_w):
                ack = _read_exact_pipe(self._workers[wid][2], _ACK_STRUCT.size)
                if not ack or _ACK_STRUCT.unpack(ack)[0] != 0:
                    raise RuntimeError(f"Parallel decode worker {wid} failed")

    def close(self) -> None:
        if os.getpid() != self.owner_pid or not self._workers:
            return
        if self.use_native_worker:
            try:
                _pco_fast.dispatch_and_wait(self.shm_base_ptr, CTRL_OFF, CMD_SHUTDOWN, 0, 0, 0)
            except Exception:
                pass
            for pid, _cw, _ar in self._workers:
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
        else:
            pkt = _CMD_STRUCT.pack(CMD_SHUTDOWN, 0, 0, 0)
            for pid, cw, ar in self._workers:
                for fn, arg in ((os.write, (cw, pkt)), (os.close, (cw,)), (os.close, (ar,))):
                    try:
                        fn(*arg)
                    except OSError:
                        pass
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
        self._workers.clear()
        try:
            self.mm.close()
        except Exception:
            pass


_GLOBAL_POOL: SharedMemoryDecodePool | None = None
_GLOBAL_POOL_LOCK = threading.Lock()


def get_shared_decode_pool(min_workers: int = 16) -> SharedMemoryDecodePool:
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is not None and _GLOBAL_POOL.owner_pid != os.getpid():
            _GLOBAL_POOL = None
        if _GLOBAL_POOL is None or _GLOBAL_POOL.max_workers < min_workers:
            if _GLOBAL_POOL is not None:
                _GLOBAL_POOL.close()
            _GLOBAL_POOL = SharedMemoryDecodePool(max_workers=max(16, int(min_workers)))
        return _GLOBAL_POOL


def shutdown_shared_decode_pool() -> None:
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is not None:
            _GLOBAL_POOL.close()
            _GLOBAL_POOL = None


atexit.register(shutdown_shared_decode_pool)
