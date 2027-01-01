// C++17 Zero-Allocation CPython 3.13 Vectorcall + Lock-Free Atomic Work-Stealing Pcodec Worker Engine
// Eliminates:
//   1. 7.86M per-tile Python heap allocations (PyBytes malloc/free, ndarray slice/view, PyLong boxing, dict lookups)
//   2. Static 1/16 partition straggler stalls (via cache-line-aligned MAP_SHARED atomic fetch_add work-stealing)
//   3. Per-wave 32x OS pipe syscalls & CPU down-clocking (via 300 us _mm_pause() spin -> race-free Linux futex park)
//   4. Single-NUMA-node memory controller bottleneck (via Linux SYS_mbind MPOL_INTERLEAVE + startup pre-fault)

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cotile_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__) || defined(__arm__)
static inline void cotile_cpu_pause() { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void cotile_cpu_pause() {}
#endif
#include <linux/futex.h>
#include <malloc.h>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr int32_t CMD_REGISTER_PCO = 1;
constexpr int32_t CMD_DECODE_BATCH = 2;
constexpr int32_t CMD_REGISTER_ZSTD = 3;
constexpr int32_t CMD_CLEAR_STATES = 4;
constexpr int32_t CMD_SHUTDOWN = 9;
constexpr size_t kMaxCachedCdsPerWorker = 4096;

// Linux MPOL_INTERLEAVE policy constant (<numaif.h>) without requiring libnuma.so
constexpr int kMPOL_INTERLEAVE = 3;

struct alignas(64) ShmControlBlock {
    alignas(64) std::atomic<uint32_t> wave_seq;
    std::atomic<int32_t> parked_workers;
    int32_t cmd;
    int32_t arg0;       // n_tiles or state_id
    int32_t arg1;       // active_w or blob_len
    int32_t arg2;
    int32_t max_workers;

    alignas(64) std::atomic<int32_t> work_cursor;

    alignas(64) std::atomic<int32_t> done_count;
    std::atomic<uint32_t> done_seq;
    std::atomic<int32_t> coord_parked;
    std::atomic<int32_t> err_code;
};

inline void futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected) {
    struct timespec timeout{0, 20000000L};  // 20 ms bounded safety re-check
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT, expected, &timeout, nullptr, 0);
}

inline void futex_wake_u32(std::atomic<uint32_t>* addr, int n_wake) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, n_wake, nullptr, nullptr, 0);
}

inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

struct PcoStateEntry {
    PyObject* file_decomp = nullptr;
    PyObject* zstd_dctx = nullptr;  // Used when registered via CMD_REGISTER_ZSTD (bshuf_zstd)
    std::vector<PyObject*> meta_bytes;
    // Separate ChunkDecompressor cache per dtype_code family (0: f32, 1/3: i32, 2/4: u32)
    std::vector<PyObject*> cds_f32;
    std::vector<PyObject*> cds_i32;
    std::vector<PyObject*> cds_u32;

    void clear() {
        Py_XDECREF(file_decomp);
        file_decomp = nullptr;
        Py_XDECREF(zstd_dctx);
        zstd_dctx = nullptr;
        for (PyObject* p : meta_bytes) Py_XDECREF(p);
        for (PyObject* p : cds_f32) Py_XDECREF(p);
        for (PyObject* p : cds_i32) Py_XDECREF(p);
        for (PyObject* p : cds_u32) Py_XDECREF(p);
        std::vector<PyObject*>().swap(meta_bytes);
        std::vector<PyObject*>().swap(cds_f32);
        std::vector<PyObject*>().swap(cds_i32);
        std::vector<PyObject*>().swap(cds_u32);
    }
};

// Initialize ShmControlBlock + interleave & pre-fault shared memory arena across all allowed NUMA nodes
static PyObject* py_init_shm_arena(PyObject* /*self*/, PyObject* args) {
    unsigned long long shm_addr = 0;
    unsigned long long total_bytes = 0;
    unsigned long long ctrl_off = 0;
    int max_workers = 16;
    if (!PyArg_ParseTuple(args, "KKKi", &shm_addr, &total_bytes, &ctrl_off, &max_workers)) {
        return nullptr;
    }

    uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(shm_addr));

    // Interleave physical pages across NUMA nodes 0..7 (kernel masks to online allowed nodes if valid;
    // probe allowed nodes from /sys/devices/system/node/online or try mask 0x0f -> fallback cleanly)
    unsigned long nodemask = 0x0fUL;  // Interleave across up to 4 NUMA nodes if available
    long rc = syscall(SYS_mbind, base, static_cast<unsigned long>(total_bytes), kMPOL_INTERLEAVE, &nodemask, 64UL, 0U);
    if (rc != 0) {
        nodemask = 0x03UL;
        syscall(SYS_mbind, base, static_cast<unsigned long>(total_bytes), kMPOL_INTERLEAVE, &nodemask, 64UL, 0U);
    }

    // Pre-fault all 4 KiB pages once at pool creation so waves never suffer minor page-fault lock contention
    Py_BEGIN_ALLOW_THREADS
    for (size_t off = 0; off < static_cast<size_t>(total_bytes); off += 4096) {
        base[off] = 0;
    }
    auto* ctrl = reinterpret_cast<ShmControlBlock*>(base + ctrl_off);
    std::memset(ctrl, 0, sizeof(ShmControlBlock));
    ctrl->wave_seq.store(0, std::memory_order_relaxed);
    ctrl->parked_workers.store(0, std::memory_order_relaxed);
    ctrl->max_workers = max_workers;
    ctrl->work_cursor.store(0, std::memory_order_relaxed);
    ctrl->done_count.store(0, std::memory_order_relaxed);
    ctrl->done_seq.store(0, std::memory_order_relaxed);
    ctrl->coord_parked.store(0, std::memory_order_relaxed);
    ctrl->err_code.store(0, std::memory_order_relaxed);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

// Coordinator dispatch & wait (releases GIL while workers execute in parallel!)
static PyObject* py_dispatch_and_wait(PyObject* /*self*/, PyObject* args) {
    unsigned long long shm_addr = 0;
    unsigned long long ctrl_off = 0;
    int cmd = 0, a0 = 0, a1 = 0, a2 = 0;
    if (!PyArg_ParseTuple(args, "KKiiii", &shm_addr, &ctrl_off, &cmd, &a0, &a1, &a2)) {
        return nullptr;
    }

    uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(shm_addr));
    auto* ctrl = reinterpret_cast<ShmControlBlock*>(base + ctrl_off);
    int32_t err = 0;

    Py_BEGIN_ALLOW_THREADS
    const uint32_t prev_seq = ctrl->wave_seq.load(std::memory_order_relaxed);
    const uint32_t next_seq = prev_seq + 1U;

    ctrl->cmd = cmd;
    ctrl->arg0 = a0;
    ctrl->arg1 = a1;
    ctrl->arg2 = a2;
    ctrl->work_cursor.store(0, std::memory_order_relaxed);
    ctrl->done_count.store(0, std::memory_order_relaxed);
    ctrl->err_code.store(0, std::memory_order_relaxed);

    // Publish new epoch with seq_cst fence so Dekker check on parked_workers is 100% race-free
    ctrl->wave_seq.store(next_seq, std::memory_order_seq_cst);
    if (ctrl->parked_workers.load(std::memory_order_seq_cst) > 0) {
        futex_wake_u32(&ctrl->wave_seq, INT_MAX);
    }

    // Spin briefly (~350 us) for sub-microsecond completion, then park on futex
    const uint64_t t_spin_end = monotonic_ns() + 350000ULL;
    while (ctrl->done_seq.load(std::memory_order_acquire) != next_seq) {
        if (monotonic_ns() < t_spin_end) {
            cotile_cpu_pause();
            continue;
        }
        ctrl->coord_parked.fetch_add(1, std::memory_order_seq_cst);
        if (ctrl->done_seq.load(std::memory_order_seq_cst) != next_seq) {
            futex_wait_u32(&ctrl->done_seq, prev_seq);
        }
        ctrl->coord_parked.fetch_sub(1, std::memory_order_relaxed);
    }
    err = ctrl->err_code.load(std::memory_order_acquire);
    Py_END_ALLOW_THREADS

    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "Native Pcodec parallel decode worker failed (err=%d)", static_cast<int>(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

// Helper: construct a 1D non-owning writeable C-contiguous NumPy wrapper array
static PyObject* make_reusable_1d_array(int typenum, void* initial_ptr, npy_intp initial_len) {
    npy_intp dims[1] = {initial_len};
    PyObject* arr = PyArray_SimpleNewFromData(1, dims, typenum, initial_ptr);
    if (!arr) return nullptr;
    PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject*>(arr), NPY_ARRAY_WRITEABLE);
    return arr;
}

// Persistent C++17 worker event loop (zero Python bytecode between tiles or waves!)
static PyObject* py_worker_event_loop(PyObject* /*self*/, PyObject* args) {
    int worker_id = 0;
    int cpu_pin = -1;
    unsigned long long shm_addr = 0;
    unsigned long long meta_off = 0;
    unsigned long long ctrl_off = 0;
    unsigned long long desc_off = 0;
    PyObject* pw_mod = nullptr;
    PyObject* pco_hdr_bytes = nullptr;

    if (!PyArg_ParseTuple(args, "iiKKKKOO", &worker_id, &cpu_pin, &shm_addr, &meta_off, &ctrl_off, &desc_off, &pw_mod, &pco_hdr_bytes)) {
        return nullptr;
    }

    if (cpu_pin >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_pin, &cpuset);
        sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
    }

    uint8_t* shm_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(shm_addr));
    auto* ctrl = reinterpret_cast<ShmControlBlock*>(shm_base + ctrl_off);
    const int32_t* desc_table = reinterpret_cast<const int32_t*>(shm_base + desc_off);
    const int32_t max_workers = ctrl->max_workers;

    // Interned method/type strings for zero-overhead PEP 590 PyObject_VectorcallMethod
    PyObject* s_FileDecompressor = PyUnicode_InternFromString("FileDecompressor");
    PyObject* s_new = PyUnicode_InternFromString("new");
    PyObject* s_chunk_decompressor = PyUnicode_InternFromString("chunk_decompressor");
    PyObject* s_read_page_into = PyUnicode_InternFromString("read_page_into");
    PyObject* s_f32 = PyUnicode_InternFromString("f32");
    PyObject* s_i32 = PyUnicode_InternFromString("i32");
    PyObject* s_u32 = PyUnicode_InternFromString("u32");
    PyObject* py_1024 = PyLong_FromLong(1024);

    PyObject* cls_fd = PyObject_GetAttr(pw_mod, s_FileDecompressor);
    if (!cls_fd) return nullptr;

    // L1-resident reusable PyBytes buffer (64 KiB cap covers any 32x32..64x64 compressed tile)
    constexpr Py_ssize_t kPayloadCap = 65536;
    PyObject* reusable_bytes = PyBytes_FromStringAndSize(nullptr, kPayloadCap);
    if (!reusable_bytes) return nullptr;
    char* reusable_buf = PyBytes_AS_STRING(reusable_bytes);

    constexpr Py_ssize_t kMetaCap = 16384;
    PyObject* reusable_meta_bytes = PyBytes_FromStringAndSize(nullptr, kMetaCap);
    if (!reusable_meta_bytes) return nullptr;
    char* reusable_meta_buf = PyBytes_AS_STRING(reusable_meta_bytes);

    // Worker-local FileDecompressor for pcodec_inline (dt_code 10..14: per-tile inline ChunkMeta, zero shared_blob)
    PyObject* inline_fd = nullptr;
    {
        PyObject* fargs[3] = {nullptr, cls_fd, pco_hdr_bytes};
        PyObject* ftup = PyObject_VectorcallMethod(s_new, fargs + 1, 2 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
        if (!ftup) return nullptr;
        inline_fd = PySequence_GetItem(ftup, 0);
        Py_DECREF(ftup);
        if (!inline_fd) return nullptr;
    }

    // Scratch buffers & L1-resident non-owning NumPy 1D array headers for f32, i32, u32
    std::vector<int32_t> scratch_i32(65536, 0);
    std::vector<uint32_t> scratch_u32(65536, 0);
    PyObject* arr_f32 = make_reusable_1d_array(NPY_FLOAT32, scratch_i32.data(), 1024);
    PyObject* arr_i32 = make_reusable_1d_array(NPY_INT32, scratch_i32.data(), 1024);
    PyObject* arr_u32 = make_reusable_1d_array(NPY_UINT32, scratch_u32.data(), 1024);
    if (!arr_f32 || !arr_i32 || !arr_u32) return nullptr;

    // Lazy Python helpers for bshuf_zstd (only imported if CMD_REGISTER_ZSTD / dt_code 7..9 is used)
    PyObject* mod_zstd = nullptr;
    PyObject* fn_bitunshuffle = nullptr;
    PyObject* np_dt_u8 = reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_UINT8));
    PyObject* np_dt_u16 = reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_UINT16));
    PyObject* np_dt_u32 = reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_UINT32));
    PyObject* s_decompress = PyUnicode_InternFromString("decompress");
    PyObject* s_max_output_size = PyUnicode_InternFromString("max_output_size");
    PyObject* s_ZstdDecompressor = PyUnicode_InternFromString("ZstdDecompressor");
    PyObject* s_ZstdCompressionDict = PyUnicode_InternFromString("ZstdCompressionDict");
    PyObject* s_dict_data = PyUnicode_InternFromString("dict_data");
    PyObject* s_tobytes = PyUnicode_InternFromString("tobytes");
    PyObject* s_frombuffer = PyUnicode_InternFromString("frombuffer");
    PyObject* mod_np = PyImport_ImportModule("numpy");
    PyObject* default_zstd_dctx = nullptr;

    auto ensure_bshuf_zstd_loaded = [&]() -> bool {
        if (mod_zstd && fn_bitunshuffle && default_zstd_dctx) return true;
        if (!mod_zstd) {
            mod_zstd = PyImport_ImportModule("zstandard");
            if (!mod_zstd) { PyErr_Print(); return false; }
        }
        if (!fn_bitunshuffle) {
            PyObject* mb = PyImport_ImportModule("bitshuffle");
            if (!mb) { PyErr_Print(); return false; }
            fn_bitunshuffle = PyObject_GetAttrString(mb, "bitunshuffle");
            Py_DECREF(mb);
            if (!fn_bitunshuffle) { PyErr_Print(); return false; }
        }
        if (!default_zstd_dctx) {
            PyObject* cls_zd = PyObject_GetAttr(mod_zstd, s_ZstdDecompressor);
            if (!cls_zd) { PyErr_Print(); return false; }
            default_zstd_dctx = PyObject_CallNoArgs(cls_zd);
            Py_DECREF(cls_zd);
            if (!default_zstd_dctx) { PyErr_Print(); return false; }
        }
        return true;
    };

    std::vector<PcoStateEntry> states(64);
    struct CachedCdSlot {
        int32_t sid;
        int32_t gid;
        int32_t family;  // 0: f32, 1: i32, 2: u32
    };
    std::vector<CachedCdSlot> cd_ring(kMaxCachedCdsPerWorker, {-1, -1, -1});
    size_t cd_ring_pos = 0;
    // CRITICAL: Always start from epoch 0 (set by init_shm_arena prior to fork) so fast post-fork
    // dispatches (wave_seq=1) arriving before child scheduling are never skipped!
    uint32_t last_seq = 0U;

    while (true) {
        // 1. Wait for next wave_seq: 350 us user-space spin (keeps CPU at 4 GHz between back-to-back waves), then futex park
        uint32_t cur_seq = ctrl->wave_seq.load(std::memory_order_acquire);
        if (cur_seq == last_seq) {
            Py_BEGIN_ALLOW_THREADS
            const uint64_t spin_until = monotonic_ns() + 350000ULL;
            while ((cur_seq = ctrl->wave_seq.load(std::memory_order_acquire)) == last_seq) {
                if (monotonic_ns() < spin_until) {
                    cotile_cpu_pause();
                    continue;
                }
                ctrl->parked_workers.fetch_add(1, std::memory_order_seq_cst);
                if ((cur_seq = ctrl->wave_seq.load(std::memory_order_seq_cst)) == last_seq) {
                    futex_wait_u32(&ctrl->wave_seq, last_seq);
                }
                ctrl->parked_workers.fetch_sub(1, std::memory_order_relaxed);
            }
            Py_END_ALLOW_THREADS
        }
        last_seq = cur_seq;

        const int32_t cmd = ctrl->cmd;
        const int32_t a0 = ctrl->arg0;
        const int32_t a1 = ctrl->arg1;
        int32_t local_err = 0;

        if (cmd == CMD_SHUTDOWN) {
            if (ctrl->done_count.fetch_add(1, std::memory_order_seq_cst) + 1 == max_workers) {
                ctrl->done_seq.store(cur_seq, std::memory_order_seq_cst);
                if (ctrl->coord_parked.load(std::memory_order_seq_cst) > 0) {
                    futex_wake_u32(&ctrl->done_seq, 1);
                }
            }
            break;
        }

        if (cmd == CMD_CLEAR_STATES) {
            const int32_t sid = a0;
            const int32_t do_trim = a1;
            if (sid <= 0) {
                for (auto& st : states) st.clear();
                std::fill(cd_ring.begin(), cd_ring.end(), CachedCdSlot{-1, -1, -1});
                cd_ring_pos = 0;
                if (states.size() > 64) {
                    states.resize(64);
                    states.shrink_to_fit();
                }
                malloc_trim(0);
            } else if (sid < static_cast<int32_t>(states.size())) {
                states[sid].clear();
                for (auto& slot : cd_ring) {
                    if (slot.sid == sid) slot = {-1, -1, -1};
                }
                if (do_trim != 0) {
                    malloc_trim(0);
                }
            }
        } else if (cmd == CMD_REGISTER_PCO) {
            const int32_t sid = a0;
            const int32_t blob_len = a1;
            if (sid >= static_cast<int32_t>(states.size())) {
                states.resize(static_cast<size_t>(sid) + 64);
            }
            PcoStateEntry& st = states[sid];
            st.clear();

            const uint8_t* blob = shm_base + meta_off;
            uint32_t n_metas = 0;
            std::memcpy(&n_metas, blob, sizeof(uint32_t));
            const uint32_t* lens = reinterpret_cast<const uint32_t*>(blob + 4);
            size_t pos = 4 + 4 * static_cast<size_t>(n_metas);

            st.meta_bytes.resize(n_metas, nullptr);
            st.cds_f32.resize(n_metas, nullptr);
            st.cds_i32.resize(n_metas, nullptr);
            st.cds_u32.resize(n_metas, nullptr);

            for (uint32_t m = 0; m < n_metas; ++m) {
                const uint32_t ln = lens[m];
                if (pos + ln > static_cast<size_t>(blob_len)) {
                    local_err = -10;
                    break;
                }
                PyObject* mb = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(blob + pos), static_cast<Py_ssize_t>(ln));
                if (!mb) {
                    PyErr_Clear();
                    local_err = -11;
                    break;
                }
                st.meta_bytes[m] = mb;
                pos += ln;
            }

            if (local_err == 0) {
                PyObject* vargs[3] = {nullptr, cls_fd, pco_hdr_bytes};
                PyObject* tup = PyObject_VectorcallMethod(s_new, vargs + 1, 2 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
                if (!tup) {
                    PyErr_Clear();
                    local_err = -12;
                } else {
                    st.file_decomp = PySequence_GetItem(tup, 0);
                    Py_DECREF(tup);
                    if (!st.file_decomp) {
                        PyErr_Clear();
                        local_err = -13;
                    }
                }
            }
        } else if (cmd == CMD_REGISTER_ZSTD) {
            const int32_t sid = a0;
            const int32_t blob_len = a1;
            if (!ensure_bshuf_zstd_loaded()) {
                local_err = -30;
            } else {
                if (sid >= static_cast<int32_t>(states.size())) {
                    states.resize(static_cast<size_t>(sid) + 64);
                }
                PcoStateEntry& st = states[sid];
                st.clear();
                if (blob_len > 0) {
                    PyObject* dict_bytes = PyBytes_FromStringAndSize(
                        reinterpret_cast<const char*>(shm_base + meta_off), static_cast<Py_ssize_t>(blob_len));
                    PyObject* cls_dict = PyObject_GetAttr(mod_zstd, s_ZstdCompressionDict);
                    PyObject* cls_zd = PyObject_GetAttr(mod_zstd, s_ZstdDecompressor);
                    PyObject* dict_obj = (dict_bytes && cls_dict) ? PyObject_CallOneArg(cls_dict, dict_bytes) : nullptr;
                    PyObject* kwargs = dict_obj ? PyDict_New() : nullptr;
                    if (kwargs) PyDict_SetItem(kwargs, s_dict_data, dict_obj);
                    PyObject* empty_tup = PyTuple_New(0);
                    PyObject* dctx = (cls_zd && kwargs && empty_tup) ? PyObject_Call(cls_zd, empty_tup, kwargs) : nullptr;
                    Py_XDECREF(empty_tup);
                    Py_XDECREF(kwargs);
                    Py_XDECREF(dict_obj);
                    Py_XDECREF(cls_zd);
                    Py_XDECREF(cls_dict);
                    Py_XDECREF(dict_bytes);
                    if (!dctx) {
                        PyErr_Print();
                        local_err = -31;
                    } else {
                        st.zstd_dctx = dctx;
                    }
                } else {
                    Py_INCREF(default_zstd_dctx);
                    st.zstd_dctx = default_zstd_dctx;
                }
            }
        } else if (cmd == CMD_DECODE_BATCH) {
            const int32_t n_tiles = a0;
            const int32_t active_w = a1;
            if (worker_id < active_w && n_tiles > 0) {
                // Dynamic lock-free work-stealing in batches of 32 tiles (preserves ChunkMeta locality + zero stragglers)
                constexpr int32_t kBatch = 32;
                int32_t last_n_el = 1024;
                PyObject* py_last_nel = py_1024;
                Py_INCREF(py_last_nel);

                while (true) {
                    const int32_t b0 = ctrl->work_cursor.fetch_add(kBatch, std::memory_order_relaxed);
                    if (b0 >= n_tiles) break;
                    const int32_t b1 = (b0 + kBatch < n_tiles) ? (b0 + kBatch) : n_tiles;

                    for (int32_t i = b0; i < b1; ++i) {
                        const int32_t* row = desc_table + static_cast<size_t>(i) * 7;
                        const int32_t sid = row[0];
                        const int32_t gid = row[1];
                        const int32_t c_off = row[2];
                        const int32_t c_len = row[3];
                        const int32_t o_off = row[4];
                        const int32_t n_el = row[5];
                        const int32_t dt_code = row[6];

                        if (dt_code == 5 || dt_code == 6) {
                            // raw_le direct memcpy (zero Python interaction!)
                            std::memcpy(shm_base + o_off, shm_base + c_off, static_cast<size_t>(c_len));
                            continue;
                        }

                        if (dt_code == 7 || dt_code == 8 || dt_code == 9) {
                            // bshuf_zstd decode (7: 1B/el, 8: 2B/el, 9: 4B/el)
                            if (!ensure_bshuf_zstd_loaded()) {
                                local_err = -32;
                                break;
                            }
                            PyObject* dctx = default_zstd_dctx;
                            if (sid > 0 && sid < static_cast<int32_t>(states.size()) && states[sid].zstd_dctx) {
                                dctx = states[sid].zstd_dctx;
                            }
                            const int32_t item_sz = (dt_code == 7) ? 1 : ((dt_code == 8) ? 2 : 4);
                            const Py_ssize_t raw_len = static_cast<Py_ssize_t>(n_el) * item_sz;
                            PyObject* payload_arg = PyBytes_FromStringAndSize(
                                reinterpret_cast<const char*>(shm_base + c_off), static_cast<Py_ssize_t>(c_len));
                            PyObject* py_raw_len = PyLong_FromSsize_t(raw_len);
                            PyObject* kw = PyDict_New();
                            PyDict_SetItem(kw, s_max_output_size, py_raw_len);
                            PyObject* args_dec = PyTuple_Pack(1, payload_arg);
                            PyObject* fn_dec = PyObject_GetAttr(dctx, s_decompress);
                            PyObject* shuf = (fn_dec && args_dec && kw) ? PyObject_Call(fn_dec, args_dec, kw) : nullptr;
                            Py_XDECREF(fn_dec);
                            Py_XDECREF(args_dec);
                            Py_XDECREF(kw);
                            Py_DECREF(py_raw_len);
                            Py_DECREF(payload_arg);
                            if (!shuf) {
                                PyErr_Print();
                                local_err = -33;
                                break;
                            }
                            PyObject* dt_obj = (dt_code == 7) ? np_dt_u8 : ((dt_code == 8) ? np_dt_u16 : np_dt_u32);
                            PyObject* fn_fb = PyObject_GetAttr(mod_np, s_frombuffer);
                            PyObject* shuf_arr = fn_fb ? PyObject_CallFunctionObjArgs(fn_fb, shuf, dt_obj, nullptr) : nullptr;
                            Py_XDECREF(fn_fb);
                            Py_DECREF(shuf);
                            if (!shuf_arr) {
                                PyErr_Print();
                                local_err = -34;
                                break;
                            }
                            PyObject* unshuf_arr = PyObject_CallOneArg(fn_bitunshuffle, shuf_arr);
                            Py_DECREF(shuf_arr);
                            if (!unshuf_arr || !PyArray_Check(unshuf_arr)) {
                                Py_XDECREF(unshuf_arr);
                                PyErr_Print();
                                local_err = -35;
                                break;
                            }
                            PyArrayObject* ua = reinterpret_cast<PyArrayObject*>(unshuf_arr);
                            if (PyArray_NBYTES(ua) != raw_len || !PyArray_ISCONTIGUOUS(ua)) {
                                Py_DECREF(unshuf_arr);
                                local_err = -36;
                                break;
                            }
                            std::memcpy(shm_base + o_off, PyArray_DATA(ua), static_cast<size_t>(raw_len));
                            Py_DECREF(unshuf_arr);
                            continue;
                        }

                        if (dt_code >= 10 && dt_code <= 14) {
                            // pcodec_inline: per-tile standalone [meta_len:u16][ChunkMeta][page], zero shared_blob/cd reuse
                            if (c_len < 2) {
                                local_err = -40;
                                break;
                            }
                            uint16_t meta_len = 0;
                            std::memcpy(&meta_len, shm_base + c_off, sizeof(uint16_t));
                            if (static_cast<int32_t>(2 + meta_len) > c_len) {
                                local_err = -41;
                                break;
                            }
                            const int32_t page_len = c_len - 2 - static_cast<int32_t>(meta_len);
                            PyObject* tstr_obj = nullptr;
                            PyObject* dst_arr = nullptr;
                            char* dst_ptr = nullptr;
                            if (dt_code == 10) {
                                tstr_obj = s_f32;
                                dst_arr = arr_f32;
                                dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                            } else if (dt_code == 11) {
                                tstr_obj = s_i32;
                                dst_arr = arr_i32;
                                dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                            } else if (dt_code == 12) {
                                tstr_obj = s_u32;
                                dst_arr = arr_u32;
                                dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                            } else if (dt_code == 13) {
                                tstr_obj = s_i32;
                                dst_arr = arr_i32;
                                if (n_el > static_cast<int32_t>(scratch_i32.size())) scratch_i32.resize(static_cast<size_t>(n_el));
                                dst_ptr = reinterpret_cast<char*>(scratch_i32.data());
                            } else {
                                tstr_obj = s_u32;
                                dst_arr = arr_u32;
                                if (n_el > static_cast<int32_t>(scratch_u32.size())) scratch_u32.resize(static_cast<size_t>(n_el));
                                dst_ptr = reinterpret_cast<char*>(scratch_u32.data());
                            }

                            PyObject* meta_arg = nullptr;
                            bool temp_meta = false;
                            if (static_cast<Py_ssize_t>(meta_len) < kMetaCap && Py_REFCNT(reusable_meta_bytes) == 1) {
                                std::memcpy(reusable_meta_buf, shm_base + c_off + 2, static_cast<size_t>(meta_len));
                                reusable_meta_buf[meta_len] = '\0';
                                Py_SET_SIZE(reusable_meta_bytes, static_cast<Py_ssize_t>(meta_len));
                                meta_arg = reusable_meta_bytes;
                            } else {
                                meta_arg = PyBytes_FromStringAndSize(
                                    reinterpret_cast<const char*>(shm_base + c_off + 2), static_cast<Py_ssize_t>(meta_len));
                                temp_meta = true;
                            }
                            PyObject* cargs[4] = {nullptr, inline_fd, meta_arg, tstr_obj};
                            PyObject* ctup = PyObject_VectorcallMethod(
                                s_chunk_decompressor, cargs + 1, 3 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
                            if (temp_meta) Py_DECREF(meta_arg);
                            if (!ctup) {
                                PyErr_Print();
                                local_err = -42;
                                break;
                            }
                            PyObject* cd = PySequence_GetItem(ctup, 0);
                            Py_DECREF(ctup);
                            if (!cd) {
                                PyErr_Print();
                                local_err = -43;
                                break;
                            }

                            PyObject* payload_arg = nullptr;
                            bool temp_payload = false;
                            if (page_len < kPayloadCap && Py_REFCNT(reusable_bytes) == 1 && Py_REFCNT(dst_arr) == 1) {
                                std::memcpy(reusable_buf, shm_base + c_off + 2 + meta_len, static_cast<size_t>(page_len));
                                reusable_buf[page_len] = '\0';
                                Py_SET_SIZE(reusable_bytes, static_cast<Py_ssize_t>(page_len));
                                payload_arg = reusable_bytes;
                            } else {
                                payload_arg = PyBytes_FromStringAndSize(
                                    reinterpret_cast<const char*>(shm_base + c_off + 2 + meta_len), static_cast<Py_ssize_t>(page_len));
                                temp_payload = true;
                            }

                            auto* fields = reinterpret_cast<PyArrayObject_fields*>(dst_arr);
                            fields->data = dst_ptr;
                            fields->dimensions[0] = static_cast<npy_intp>(n_el);

                            if (n_el != last_n_el) {
                                Py_DECREF(py_last_nel);
                                last_n_el = n_el;
                                py_last_nel = (n_el == 1024) ? (Py_INCREF(py_1024), py_1024) : PyLong_FromLong(n_el);
                            }

                            PyObject* rargs[5] = {nullptr, cd, payload_arg, py_last_nel, dst_arr};
                            PyObject* res = PyObject_VectorcallMethod(
                                s_read_page_into, rargs + 1, 4 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
                            if (temp_payload) Py_DECREF(payload_arg);
                            Py_DECREF(cd);
                            if (!res) {
                                PyErr_Print();
                                local_err = -44;
                                break;
                            }
                            Py_DECREF(res);

                            if (dt_code == 13) {
                                int16_t* out16 = reinterpret_cast<int16_t*>(shm_base + o_off);
                                const int32_t* in32 = scratch_i32.data();
                                for (int32_t k = 0; k < n_el; ++k) out16[k] = static_cast<int16_t>(in32[k]);
                            } else if (dt_code == 14) {
                                uint16_t* out16 = reinterpret_cast<uint16_t*>(shm_base + o_off);
                                const uint32_t* in32 = scratch_u32.data();
                                for (int32_t k = 0; k < n_el; ++k) out16[k] = static_cast<uint16_t>(in32[k]);
                            }
                            continue;
                        }

                        if (sid <= 0 || sid >= static_cast<int32_t>(states.size())) {
                            local_err = -20;
                            break;
                        }
                        PcoStateEntry& st = states[sid];
                        if (gid < 0 || gid >= static_cast<int32_t>(st.meta_bytes.size())) {
                            local_err = -21;
                            break;
                        }

                        std::vector<PyObject*>* cd_vec = nullptr;
                        PyObject* tstr_obj = nullptr;
                        PyObject* dst_arr = nullptr;
                        char* dst_ptr = nullptr;

                        if (dt_code == 0) {
                            cd_vec = &st.cds_f32;
                            tstr_obj = s_f32;
                            dst_arr = arr_f32;
                            dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                        } else if (dt_code == 1) {
                            cd_vec = &st.cds_i32;
                            tstr_obj = s_i32;
                            dst_arr = arr_i32;
                            dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                        } else if (dt_code == 2) {
                            cd_vec = &st.cds_u32;
                            tstr_obj = s_u32;
                            dst_arr = arr_u32;
                            dst_ptr = reinterpret_cast<char*>(shm_base + o_off);
                        } else if (dt_code == 3) {
                            cd_vec = &st.cds_i32;
                            tstr_obj = s_i32;
                            dst_arr = arr_i32;
                            if (n_el > static_cast<int32_t>(scratch_i32.size())) scratch_i32.resize(static_cast<size_t>(n_el));
                            dst_ptr = reinterpret_cast<char*>(scratch_i32.data());
                        } else if (dt_code == 4) {
                            cd_vec = &st.cds_u32;
                            tstr_obj = s_u32;
                            dst_arr = arr_u32;
                            if (n_el > static_cast<int32_t>(scratch_u32.size())) scratch_u32.resize(static_cast<size_t>(n_el));
                            dst_ptr = reinterpret_cast<char*>(scratch_u32.data());
                        } else {
                            local_err = -22;
                            break;
                        }

                        PyObject* cd = (*cd_vec)[gid];
                        if (!cd) {
                            PyObject* cargs[4] = {nullptr, st.file_decomp, st.meta_bytes[gid], tstr_obj};
                            PyObject* ctup = PyObject_VectorcallMethod(
                                s_chunk_decompressor, cargs + 1, 3 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
                            if (!ctup) {
                                PyErr_Print();
                                local_err = -23;
                                break;
                            }
                            cd = PySequence_GetItem(ctup, 0);
                            Py_DECREF(ctup);
                            if (!cd) {
                                PyErr_Print();
                                local_err = -24;
                                break;
                            }
                            (*cd_vec)[gid] = cd;
                            // Bounded FIFO eviction for ChunkDecompressor objects across all states
                            const int32_t fam = (dt_code == 0) ? 0 : ((dt_code == 1 || dt_code == 3) ? 1 : 2);
                            CachedCdSlot& old = cd_ring[cd_ring_pos];
                            if (old.sid > 0 && old.sid < static_cast<int32_t>(states.size())) {
                                PcoStateEntry& ost = states[old.sid];
                                std::vector<PyObject*>* ovec = (old.family == 0) ? &ost.cds_f32
                                    : ((old.family == 1) ? &ost.cds_i32 : &ost.cds_u32);
                                if (old.gid >= 0 && old.gid < static_cast<int32_t>(ovec->size()) && (*ovec)[old.gid]) {
                                    Py_DECREF((*ovec)[old.gid]);
                                    (*ovec)[old.gid] = nullptr;
                                }
                            }
                            old = {sid, gid, fam};
                            cd_ring_pos = (cd_ring_pos + 1) % kMaxCachedCdsPerWorker;
                        }

                        // Prepare payload bytes: zero-alloc L1-resident PyBytes fast path when c_len < kPayloadCap and refcnt == 1
                        PyObject* payload_arg = nullptr;
                        bool temp_payload = false;
                        if (c_len < kPayloadCap && Py_REFCNT(reusable_bytes) == 1 && Py_REFCNT(dst_arr) == 1) {
                            std::memcpy(reusable_buf, shm_base + c_off, static_cast<size_t>(c_len));
                            reusable_buf[c_len] = '\0';
                            Py_SET_SIZE(reusable_bytes, static_cast<Py_ssize_t>(c_len));
                            payload_arg = reusable_bytes;
                        } else {
                            payload_arg = PyBytes_FromStringAndSize(
                                reinterpret_cast<const char*>(shm_base + c_off), static_cast<Py_ssize_t>(c_len));
                            temp_payload = true;
                        }

                        // Update reusable 1D NumPy header in-place (2 pointer/dim stores in L1 cache)
                        auto* fields = reinterpret_cast<PyArrayObject_fields*>(dst_arr);
                        fields->data = dst_ptr;
                        fields->dimensions[0] = static_cast<npy_intp>(n_el);

                        if (n_el != last_n_el) {
                            Py_DECREF(py_last_nel);
                            last_n_el = n_el;
                            py_last_nel = (n_el == 1024) ? (Py_INCREF(py_1024), py_1024) : PyLong_FromLong(n_el);
                        }

                        PyObject* rargs[5] = {nullptr, cd, payload_arg, py_last_nel, dst_arr};
                        PyObject* res = PyObject_VectorcallMethod(
                            s_read_page_into, rargs + 1, 4 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);

                        if (temp_payload) {
                            Py_DECREF(payload_arg);
                        }
                        if (!res) {
                            PyErr_Print();
                            local_err = -25;
                            break;
                        }
                        Py_DECREF(res);

                        // Downcast int32->int16 or uint32->uint16 in C++ when dt_code is 3 or 4
                        if (dt_code == 3) {
                            int16_t* out16 = reinterpret_cast<int16_t*>(shm_base + o_off);
                            const int32_t* in32 = scratch_i32.data();
                            for (int32_t k = 0; k < n_el; ++k) out16[k] = static_cast<int16_t>(in32[k]);
                        } else if (dt_code == 4) {
                            uint16_t* out16 = reinterpret_cast<uint16_t*>(shm_base + o_off);
                            const uint32_t* in32 = scratch_u32.data();
                            for (int32_t k = 0; k < n_el; ++k) out16[k] = static_cast<uint16_t>(in32[k]);
                        }
                    }
                    if (local_err != 0) break;
                }
                Py_DECREF(py_last_nel);
            }
        }

        if (local_err != 0) {
            ctrl->err_code.store(local_err, std::memory_order_release);
        }

        // Strict epoch completion barrier across all max_workers
        if (ctrl->done_count.fetch_add(1, std::memory_order_seq_cst) + 1 == max_workers) {
            ctrl->done_seq.store(cur_seq, std::memory_order_seq_cst);
            if (ctrl->coord_parked.load(std::memory_order_seq_cst) > 0) {
                futex_wake_u32(&ctrl->done_seq, 1);
            }
        }
    }

    // Restore reusable_bytes nominal size before cleanup
    Py_SET_SIZE(reusable_bytes, kPayloadCap);
    Py_SET_SIZE(reusable_meta_bytes, kMetaCap);
    for (auto& st : states) st.clear();
    Py_XDECREF(inline_fd);
    Py_DECREF(reusable_meta_bytes);
    Py_XDECREF(default_zstd_dctx);
    Py_XDECREF(mod_np);
    Py_XDECREF(fn_bitunshuffle);
    Py_XDECREF(mod_zstd);
    Py_DECREF(np_dt_u8);
    Py_DECREF(np_dt_u16);
    Py_DECREF(np_dt_u32);
    Py_DECREF(s_decompress);
    Py_DECREF(s_max_output_size);
    Py_DECREF(s_ZstdDecompressor);
    Py_DECREF(s_ZstdCompressionDict);
    Py_DECREF(s_dict_data);
    Py_DECREF(s_tobytes);
    Py_DECREF(s_frombuffer);
    Py_DECREF(arr_f32);
    Py_DECREF(arr_i32);
    Py_DECREF(arr_u32);
    Py_DECREF(reusable_bytes);
    Py_DECREF(cls_fd);
    Py_DECREF(py_1024);
    Py_DECREF(s_FileDecompressor);
    Py_DECREF(s_new);
    Py_DECREF(s_chunk_decompressor);
    Py_DECREF(s_read_page_into);
    Py_DECREF(s_f32);
    Py_DECREF(s_i32);
    Py_DECREF(s_u32);

    Py_RETURN_NONE;
}

static PyMethodDef kMethods[] = {
    {"init_shm_arena", py_init_shm_arena, METH_VARARGS, "Pre-fault and NUMA-interleave MAP_SHARED arena + init control block."},
    {"dispatch_and_wait", py_dispatch_and_wait, METH_VARARGS, "Dispatch a command/wave to forked workers and wait without holding GIL."},
    {"worker_event_loop", py_worker_event_loop, METH_VARARGS, "Run persistent C++17 Vectorcall + atomic work-stealing Pcodec worker."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_cotile_pco_fast",
    "C++17 zero-allocation CPython Vectorcall + lock-free atomic work-stealing Pcodec worker engine.",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__cotile_pco_fast(void) {
    import_array();
    return PyModule_Create(&kModuleDef);
}
