// Native C++17 high-QD parallel batch pread and cutout stitcher/byteswapper for CoTile (.ctile).
// 1. aco_pread_batch: executes LBA-ordered coalesced extents across N open fds into a contiguous buffer (zero GIL).
// 2. aco_stitch_cutout_u32 / u16: copies overlapping 2D tile rectangles into output cutout buffer with optional endian byteswap.

#include <errno.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int32_t pread_exact_c(int fd, uint8_t* dst, int64_t len, int64_t offset) {
    int64_t rem = len;
    int64_t off = offset;
    uint8_t* ptr = dst;
    while (rem > 0) {
        ssize_t n = ::pread(fd, ptr, static_cast<size_t>(rem), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) {
            return -2;
        }
        ptr += n;
        off += n;
        rem -= n;
    }
    return 0;
}

inline uint32_t bswap32(uint32_t v) {
    return __builtin_bswap32(v);
}

inline uint16_t bswap16(uint16_t v) {
    return __builtin_bswap16(v);
}

}  // namespace

extern "C" {

int32_t aco_pread_batch(
    const int32_t* fds,
    const int64_t* file_offsets,
    const int64_t* lengths,
    const int64_t* buf_offsets,
    int32_t n_extents,
    uint8_t* dst_buf,
    int32_t n_threads) {
    if (n_extents <= 0) return 0;

    int32_t nt = std::max<int32_t>(1, std::min<int32_t>(n_threads, n_extents));
    std::atomic<int32_t> next_idx{0};
    std::atomic<int32_t> first_err{0};

    auto worker = [&]() {
        while (true) {
            if (first_err.load(std::memory_order_relaxed) != 0) break;
            int32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_extents) break;
            int32_t rc = pread_exact_c(
                fds[idx],
                dst_buf + buf_offsets[idx],
                lengths[idx],
                file_offsets[idx]);
            if (rc != 0) {
                int32_t expected = 0;
                first_err.compare_exchange_strong(expected, rc);
                break;
            }
        }
    };

    if (nt == 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        for (int32_t t = 0; t < nt; ++t) {
            threads.emplace_back(worker);
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    return first_err.load();
}

// Fast native cutout stitcher + optional endian byteswap for a batch of requests.
// Supports itemsize 4 (float32/uint32), itemsize 2 (int16/uint16), and mode=2 (bfloat16 hi16 -> float32 << 16)
// or mode=3 (two-plane hi16 + lo16 -> exact lossless float32).
int32_t aco_stitch_batch(
    const uint64_t* tile_ptrs,
    const int32_t* tile_y0,
    const int32_t* tile_x0,
    const int32_t* tile_h,
    const int32_t* tile_w,
    const uint64_t* out_ptrs,
    const int32_t* req_y0,
    const int32_t* req_x0,
    const int32_t* req_y1,
    const int32_t* req_x1,
    const int32_t* req_tile_starts,
    const int32_t* req_tile_slots,
    int32_t n_req,
    int32_t itemsize,
    int32_t do_byteswap) {
    if (n_req <= 0) return 0;

    auto stitch_range = [&](int32_t r0, int32_t r1) -> int32_t {
        for (int32_t r = r0; r < r1; ++r) {
            const int32_t ry0 = req_y0[r];
            const int32_t rx0 = req_x0[r];
            const int32_t ry1 = req_y1[r];
            const int32_t rx1 = req_x1[r];
            const int32_t rw = rx1 - rx0;
            uint8_t* dst_base = reinterpret_cast<uint8_t*>(out_ptrs[r]);
            const int32_t ts0 = req_tile_starts[r];
            const int32_t ts1 = req_tile_starts[r + 1];

            for (int32_t ti = ts0; ti < ts1; ++ti) {
                const int32_t slot = req_tile_slots[ti];
                const int32_t ty0 = tile_y0[slot];
                const int32_t tx0 = tile_x0[slot];
                const int32_t th = tile_h[slot];
                const int32_t tw = tile_w[slot];
                const int32_t ty1 = ty0 + th;
                const int32_t tx1 = tx0 + tw;
                const int32_t iy0 = std::max(ry0, ty0);
                const int32_t iy1 = std::min(ry1, ty1);
                const int32_t ix0 = std::max(rx0, tx0);
                const int32_t ix1 = std::min(rx1, tx1);
                if (iy1 <= iy0 || ix1 <= ix0) continue;
                const int32_t copy_w = ix1 - ix0;
                const uint8_t* src_base = reinterpret_cast<const uint8_t*>(tile_ptrs[slot]);

                if (!do_byteswap) {
                    const size_t row_bytes = static_cast<size_t>(copy_w) * static_cast<size_t>(itemsize);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint8_t* sp = src_base + (static_cast<size_t>(y - ty0) * tw + (ix0 - tx0)) * itemsize;
                        uint8_t* dp = dst_base + (static_cast<size_t>(y - ry0) * rw + (ix0 - rx0)) * itemsize;
                        std::memcpy(dp, sp, row_bytes);
                    }
                } else if (itemsize == 4) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_base);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_base);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint32_t* sp = s32 + static_cast<size_t>(y - ty0) * tw + (ix0 - tx0);
                        uint32_t* dp = d32 + static_cast<size_t>(y - ry0) * rw + (ix0 - rx0);
                        for (int32_t k = 0; k < copy_w; ++k) {
                            dp[k] = bswap32(sp[k]);
                        }
                    }
                } else if (itemsize == 2) {
                    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src_base);
                    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst_base);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint16_t* sp = s16 + static_cast<size_t>(y - ty0) * tw + (ix0 - tx0);
                        uint16_t* dp = d16 + static_cast<size_t>(y - ry0) * rw + (ix0 - rx0);
                        for (int32_t k = 0; k < copy_w; ++k) {
                            dp[k] = bswap16(sp[k]);
                        }
                    }
                } else {
                    return -1;
                }
            }
        }
        return 0;
    };

    if (n_req < 128) {
        return stitch_range(0, n_req);
    }
    int32_t nt = std::min<int32_t>(8, (n_req + 127) / 128);
    std::vector<std::thread> threads;
    std::atomic<int32_t> err{0};
    threads.reserve(static_cast<size_t>(nt));
    int32_t chunk = (n_req + nt - 1) / nt;
    for (int32_t t = 0; t < nt; ++t) {
        int32_t a = t * chunk;
        int32_t b = std::min<int32_t>(n_req, a + chunk);
        if (a >= b) break;
        threads.emplace_back([&, a, b]() {
            int32_t rc = stitch_range(a, b);
            if (rc != 0) err.store(rc, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    return err.load();
}

// Fast native stitcher for two-plane float32 (hi16 little-endian u16, optional lo16 little-endian u16 -> float32).
// If lo_tile_ptrs == nullptr, reconstructs exact bfloat16 (hi16 << 16) with zero lo16 touch.
// If lo_tile_ptrs != nullptr, reconstructs exact lossless float32 ((hi16 << 16) | lo16).
int32_t aco_stitch_twoplane_f32_batch(
    const uint64_t* hi_tile_ptrs,
    const uint64_t* lo_tile_ptrs,
    const int32_t* tile_y0,
    const int32_t* tile_x0,
    const int32_t* tile_h,
    const int32_t* tile_w,
    const uint64_t* out_ptrs,
    const int32_t* req_y0,
    const int32_t* req_x0,
    const int32_t* req_y1,
    const int32_t* req_x1,
    const int32_t* req_tile_starts,
    const int32_t* req_tile_slots,
    int32_t n_req,
    int32_t do_byteswap) {
    if (n_req <= 0) return 0;

    auto stitch_range = [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const int32_t ry0 = req_y0[r];
            const int32_t rx0 = req_x0[r];
            const int32_t ry1 = req_y1[r];
            const int32_t rx1 = req_x1[r];
            const int32_t rw = rx1 - rx0;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(out_ptrs[r]);
            const int32_t ts0 = req_tile_starts[r];
            const int32_t ts1 = req_tile_starts[r + 1];

            for (int32_t ti = ts0; ti < ts1; ++ti) {
                const int32_t slot = req_tile_slots[ti];
                const int32_t ty0 = tile_y0[slot];
                const int32_t tx0 = tile_x0[slot];
                const int32_t th = tile_h[slot];
                const int32_t tw = tile_w[slot];
                const int32_t iy0 = std::max(ry0, ty0);
                const int32_t iy1 = std::min(ry1, ty0 + th);
                const int32_t ix0 = std::max(rx0, tx0);
                const int32_t ix1 = std::min(rx1, tx0 + tw);
                if (iy1 <= iy0 || ix1 <= ix0) continue;
                const int32_t copy_w = ix1 - ix0;
                const uint16_t* hi_base = reinterpret_cast<const uint16_t*>(hi_tile_ptrs[slot]);
                const uint16_t* lo_base = lo_tile_ptrs ? reinterpret_cast<const uint16_t*>(lo_tile_ptrs[slot]) : nullptr;

                for (int32_t y = iy0; y < iy1; ++y) {
                    const size_t s_off = static_cast<size_t>(y - ty0) * tw + (ix0 - tx0);
                    const uint16_t* hp = hi_base + s_off;
                    uint32_t* dp = d32 + static_cast<size_t>(y - ry0) * rw + (ix0 - rx0);
                    if (!lo_base) {
                        if (!do_byteswap) {
                            for (int32_t k = 0; k < copy_w; ++k) {
                                dp[k] = static_cast<uint32_t>(hp[k]) << 16;
                            }
                        } else {
                            for (int32_t k = 0; k < copy_w; ++k) {
                                dp[k] = bswap32(static_cast<uint32_t>(hp[k]) << 16);
                            }
                        }
                    } else {
                        const uint16_t* lp = lo_base + s_off;
                        if (!do_byteswap) {
                            for (int32_t k = 0; k < copy_w; ++k) {
                                dp[k] = (static_cast<uint32_t>(hp[k]) << 16) | static_cast<uint32_t>(lp[k]);
                            }
                        } else {
                            for (int32_t k = 0; k < copy_w; ++k) {
                                uint32_t v = (static_cast<uint32_t>(hp[k]) << 16) | static_cast<uint32_t>(lp[k]);
                                dp[k] = bswap32(v);
                            }
                        }
                    }
                }
            }
        }
    };

    if (n_req < 128) {
        stitch_range(0, n_req);
        return 0;
    }
    int32_t nt = std::min<int32_t>(8, (n_req + 127) / 128);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    int32_t chunk = (n_req + nt - 1) / nt;
    for (int32_t t = 0; t < nt; ++t) {
        int32_t a = t * chunk;
        int32_t b = std::min<int32_t>(n_req, a + chunk);
        if (a >= b) break;
        threads.emplace_back([&, a, b]() { stitch_range(a, b); });
    }
    for (auto& th : threads) th.join();
    return 0;
}

// 4. Fast C++ ROI -> tile CSR mapper (supports standard grid + inline_overlap_snr / inline_overlap_mag local-zone resolution).
// Replaces millions of Python list/int/set allocations with flat int32 CSR arrays in microseconds.
int32_t aco_map_rois_to_tiles_csr(
    const int32_t* req_bands,
    const int32_t* req_y0,
    const int32_t* req_x0,
    const int32_t* req_y1,
    const int32_t* req_x1,
    int32_t n_req,
    int32_t tile_px,
    int32_t nb_y,
    int32_t nb_x,
    int32_t ipb,
    int32_t n_bands,
    const uint8_t* tile_zone,
    const int64_t* tile_offset,
    int32_t has_inline_copies,
    const int32_t* ic_starts,
    const int32_t* ic_zones,
    const int64_t* ic_offs,
    const int32_t* ic_ids,
    int64_t max_local_bytes,
    int32_t* out_req_starts,
    int32_t* out_req_tiles,
    int32_t max_req_tiles,
    int32_t* out_uniq_tiles) {
    if (n_req <= 0) {
        out_req_starts[0] = 0;
        return 0;
    }

    const int32_t n_total_items = n_bands * ipb;
    std::vector<uint8_t> hit_bmap(static_cast<size_t>(n_total_items), 0);

    // Cache last spatial ROI because multi-band targets frequently arrive with identical (y0, x0, y1, x1)
    int32_t prev_y0 = -1, prev_x0 = -1, prev_y1 = -1, prev_x1 = -1;
    std::vector<int32_t> cached_sp;
    cached_sp.reserve(32);
    std::vector<int32_t> sp_buf;
    sp_buf.reserve(32);

    struct Cand {
        int32_t z;
        int64_t off;
        int32_t id;
    };

    int32_t cursor = 0;
    out_req_starts[0] = 0;

    for (int32_t r = 0; r < n_req; ++r) {
        const int32_t y0 = req_y0[r];
        const int32_t x0 = req_x0[r];
        const int32_t y1 = req_y1[r];
        const int32_t x1 = req_x1[r];

        if (y0 == prev_y0 && x0 == prev_x0 && y1 == prev_y1 && x1 == prev_x1) {
            // Reuse cached_sp directly
        } else {
            sp_buf.clear();
            const int32_t ty0 = std::max<int32_t>(0, y0 / tile_px);
            const int32_t ty1 = std::min<int32_t>(nb_y - 1, (y1 - 1) / tile_px);
            const int32_t tx0 = std::max<int32_t>(0, x0 / tile_px);
            const int32_t tx1 = std::min<int32_t>(nb_x - 1, (x1 - 1) / tile_px);
            for (int32_t ty = ty0; ty <= ty1; ++ty) {
                const int32_t row_off = ty * nb_x;
                for (int32_t tx = tx0; tx <= tx1; ++tx) {
                    sp_buf.push_back(row_off + tx);
                }
            }

            const size_t n_sp = sp_buf.size();
            if (has_inline_copies && n_sp > 1 && ic_starts != nullptr) {
                const int32_t z0 = static_cast<int32_t>(tile_zone[sp_buf[0]]);
                bool multi_z = false;
                for (size_t j = 1; j < n_sp; ++j) {
                    if (static_cast<int32_t>(tile_zone[sp_buf[j]]) != z0) {
                        multi_z = true;
                        break;
                    }
                }
                if (multi_z) {
                    // Build candidate list per spatial tile
                    std::vector<Cand> all_cands;
                    std::vector<int32_t> c_ofs(n_sp + 1, 0);
                    all_cands.reserve(n_sp * 3);
                    uint32_t common_mask = 0xFFFFFFFFu;
                    int32_t z_cnt[32] = {0};
                    int32_t max_z_seen = 0;

                    for (size_t j = 0; j < n_sp; ++j) {
                        const int32_t t = sp_buf[j];
                        const int32_t s0 = ic_starts[t];
                        const int32_t s1 = ic_starts[t + 1];
                        uint32_t mask_j = 0;
                        c_ofs[j] = static_cast<int32_t>(all_cands.size());
                        if (s1 > s0) {
                            for (int32_t p = s0; p < s1; ++p) {
                                const int32_t zz = ic_zones[p];
                                all_cands.push_back({zz, ic_offs[p], ic_ids[p]});
                                if (zz >= 0 && zz < 32) {
                                    mask_j |= (1u << zz);
                                    z_cnt[zz] += 1;
                                    if (zz > max_z_seen) max_z_seen = zz;
                                }
                            }
                        } else {
                            const int32_t zz = static_cast<int32_t>(tile_zone[t]);
                            all_cands.push_back({zz, tile_offset[t], t});
                            if (zz >= 0 && zz < 32) {
                                mask_j |= (1u << zz);
                                z_cnt[zz] += 1;
                                if (zz > max_z_seen) max_z_seen = zz;
                            }
                        }
                    }
                    c_ofs[n_sp] = static_cast<int32_t>(all_cands.size());
                    for (size_t j = 0; j < n_sp; ++j) {
                        uint32_t mj = 0;
                        for (int32_t p = c_ofs[j]; p < c_ofs[j + 1]; ++p) {
                            if (all_cands[p].z >= 0 && all_cands[p].z < 32) mj |= (1u << all_cands[p].z);
                        }
                        common_mask &= mj;
                    }

                    bool found_common = false;
                    int32_t best_z = 999;
                    int64_t best_spn = (1LL << 60);
                    std::vector<int32_t> best_sp(n_sp);

                    if (common_mask != 0) {
                        std::vector<int32_t> cur_pick_id(n_sp);
                        for (int32_t z = 0; z <= max_z_seen; ++z) {
                            if (!(common_mask & (1u << z))) continue;
                            int64_t anchor = 0;
                            for (int32_t p = c_ofs[0]; p < c_ofs[1]; ++p) {
                                if (all_cands[p].z == z) {
                                    anchor = all_cands[p].off;
                                    break;
                                }
                            }
                            int64_t min_o = (1LL << 60), max_o = -(1LL << 60);
                            for (size_t j = 0; j < n_sp; ++j) {
                                int64_t best_d = (1LL << 60), pick_o = 0;
                                int32_t pick_i = sp_buf[j];
                                for (int32_t p = c_ofs[j]; p < c_ofs[j + 1]; ++p) {
                                    if (all_cands[p].z != z) continue;
                                    int64_t d = std::abs(all_cands[p].off - anchor);
                                    if (d < best_d) {
                                        best_d = d;
                                        pick_o = all_cands[p].off;
                                        pick_i = all_cands[p].id;
                                    }
                                }
                                cur_pick_id[j] = pick_i;
                                if (pick_o < min_o) min_o = pick_o;
                                if (pick_o > max_o) max_o = pick_o;
                            }
                            const int64_t spn_b = max_o - min_o;
                            if (spn_b <= max_local_bytes && (z < best_z || (z == best_z && spn_b < best_spn))) {
                                best_z = z;
                                best_spn = spn_b;
                                best_sp = cur_pick_id;
                                found_common = true;
                            }
                        }
                    }

                    if (found_common) {
                        sp_buf = best_sp;
                    } else {
                        int32_t z_dom = 0;
                        int32_t best_cnt = -1;
                        for (int32_t z = 0; z <= max_z_seen; ++z) {
                            if (z_cnt[z] > best_cnt) {
                                best_cnt = z_cnt[z];
                                z_dom = z;
                            }
                        }
                        std::vector<int64_t> dom_offs;
                        dom_offs.reserve(all_cands.size());
                        for (const auto& cd : all_cands) {
                            if (cd.z == z_dom) dom_offs.push_back(cd.off);
                        }
                        std::sort(dom_offs.begin(), dom_offs.end());
                        const int64_t anchor_d = dom_offs.empty() ? 0 : dom_offs[dom_offs.size() / 2];
                        for (size_t j = 0; j < n_sp; ++j) {
                            int64_t best_d = (1LL << 60);
                            int32_t pick_i = -1;
                            for (int32_t p = c_ofs[j]; p < c_ofs[j + 1]; ++p) {
                                if (all_cands[p].z != z_dom) continue;
                                int64_t d = std::abs(all_cands[p].off - anchor_d);
                                if (d < best_d) {
                                    best_d = d;
                                    pick_i = all_cands[p].id;
                                }
                            }
                            if (pick_i >= 0 && best_d <= max_local_bytes) {
                                sp_buf[j] = pick_i;
                            }
                        }
                    }
                }
            }
            cached_sp = sp_buf;
            prev_y0 = y0;
            prev_x0 = x0;
            prev_y1 = y1;
            prev_x1 = x1;
        }

        const int32_t b_off = req_bands[r] * ipb;
        const int32_t n_sp = static_cast<int32_t>(cached_sp.size());
        if (cursor + n_sp > max_req_tiles) return -2;
        for (int32_t j = 0; j < n_sp; ++j) {
            const int32_t tidx = b_off + cached_sp[j];
            out_req_tiles[cursor++] = tidx;
            hit_bmap[tidx] = 1;
        }
        out_req_starts[r + 1] = cursor;
    }

    int32_t n_uniq = 0;
    for (int32_t t = 0; t < n_total_items; ++t) {
        if (hit_bmap[t]) {
            out_uniq_tiles[n_uniq++] = t;
        }
    }
    return n_uniq;
}

// 5. Fast C++ shared-memory Pcodec descriptor builder + direct-indexed tile slot mapper (replaces Python loops & dict).
int32_t aco_fill_shm_container_desc(
    int32_t n_ext,
    const int64_t* ext_file_offs,
    const int64_t* ext_buf_offs,
    const int32_t* ext_t_starts,
    const int32_t* ext_tiles,
    int32_t ipb,
    int32_t n_total_items,
    int64_t shm_io_base,
    uint64_t shm_ptr0,
    int32_t itemsize,
    const int64_t* tile_offset,
    const int32_t* tile_length,
    const int32_t* tile_group,
    const int32_t* item_h,
    const int32_t* item_w,
    const int32_t* band_sids,
    const int32_t* band_dtcs,
    const int32_t* req_tiles,
    int32_t n_req_tile_refs,
    int32_t desc_cursor_in,
    int32_t max_desc,
    int32_t out_cursor_in,
    int32_t out_arena_end,
    int32_t* shm_desc_table,
    uint64_t* out_tile_ptrs,
    int32_t* out_tile_sp_ids,
    int32_t* out_req_slots,
    int32_t* out_n_c_tiles,
    int32_t* out_desc_cursor,
    int32_t* out_arena_cursor) {
    std::vector<int32_t> slot_lut(static_cast<size_t>(n_total_items), -1);
    int32_t local_cnt = 0;
    int32_t d_cur = desc_cursor_in;
    int32_t o_cur = out_cursor_in;

    for (int32_t ei = 0; ei < n_ext; ++ei) {
        const int64_t base_bo = ext_buf_offs[ei];
        const int64_t ext_off = ext_file_offs[ei];
        const int32_t ts0 = ext_t_starts[ei];
        const int32_t ts1 = ext_t_starts[ei + 1];

        for (int32_t k = ts0; k < ts1; ++k) {
            const int32_t tidx = ext_tiles[k];
            if (slot_lut[tidx] >= 0) continue;
            if (d_cur >= max_desc) return -2;

            const int32_t b_idx = tidx / ipb;
            const int32_t sp_i = tidx % ipb;
            const int64_t c_off64 = shm_io_base + base_bo + (tile_offset[tidx] - ext_off);
            const int32_t n_el = item_h[sp_i] * item_w[sp_i];
            const int32_t n_ob = n_el * itemsize;
            if (o_cur + n_ob > out_arena_end) return -3;

            int32_t* row = shm_desc_table + static_cast<size_t>(d_cur) * 7;
            row[0] = band_sids[b_idx];
            row[1] = tile_group[tidx];
            row[2] = static_cast<int32_t>(c_off64);
            row[3] = tile_length[tidx];
            row[4] = o_cur;
            row[5] = n_el;
            row[6] = band_dtcs[b_idx];

            slot_lut[tidx] = local_cnt;
            out_tile_ptrs[local_cnt] = shm_ptr0 + static_cast<uint64_t>(o_cur);
            out_tile_sp_ids[local_cnt] = sp_i;

            local_cnt += 1;
            d_cur += 1;
            o_cur += n_ob;
        }
    }

    for (int32_t r = 0; r < n_req_tile_refs; ++r) {
        const int32_t sl = slot_lut[req_tiles[r]];
        if (sl < 0) return -4;
        out_req_slots[r] = sl;
    }

    *out_n_c_tiles = local_cnt;
    *out_desc_cursor = d_cur;
    *out_arena_cursor = o_cur;
    return 0;
}

// 6. Contiguous-slab cutout stitcher (writes all n_req cutouts into ONE contiguous uint8 slab instead of 1M+ small mallocs).
int32_t aco_stitch_slab_batch(
    const uint64_t* tile_ptrs,
    const int32_t* tile_y0,
    const int32_t* tile_x0,
    const int32_t* tile_h,
    const int32_t* tile_w,
    uint8_t* slab_base,
    const int64_t* req_out_offs,
    const int32_t* req_y0,
    const int32_t* req_x0,
    const int32_t* req_y1,
    const int32_t* req_x1,
    const int32_t* req_tile_starts,
    const int32_t* req_tile_slots,
    int32_t n_req,
    int32_t itemsize,
    int32_t do_byteswap) {
    if (n_req <= 0) return 0;

    auto stitch_range = [&](int32_t r0, int32_t r1) -> int32_t {
        for (int32_t r = r0; r < r1; ++r) {
            const int32_t ry0 = req_y0[r];
            const int32_t rx0 = req_x0[r];
            const int32_t ry1 = req_y1[r];
            const int32_t rx1 = req_x1[r];
            const int32_t rw = rx1 - rx0;
            uint8_t* dst_base = slab_base + req_out_offs[r];
            const int32_t ts0 = req_tile_starts[r];
            const int32_t ts1 = req_tile_starts[r + 1];

            for (int32_t ti = ts0; ti < ts1; ++ti) {
                const int32_t slot = req_tile_slots[ti];
                const int32_t ty0 = tile_y0[slot];
                const int32_t tx0 = tile_x0[slot];
                const int32_t th = tile_h[slot];
                const int32_t tw = tile_w[slot];
                const int32_t iy0 = std::max(ry0, ty0);
                const int32_t iy1 = std::min(ry1, ty0 + th);
                const int32_t ix0 = std::max(rx0, tx0);
                const int32_t ix1 = std::min(rx1, tx0 + tw);
                if (iy1 <= iy0 || ix1 <= ix0) continue;
                const int32_t copy_w = ix1 - ix0;
                const uint8_t* src_base = reinterpret_cast<const uint8_t*>(tile_ptrs[slot]);

                if (!do_byteswap) {
                    const size_t row_bytes = static_cast<size_t>(copy_w) * static_cast<size_t>(itemsize);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint8_t* sp = src_base + (static_cast<size_t>(y - ty0) * tw + (ix0 - tx0)) * itemsize;
                        uint8_t* dp = dst_base + (static_cast<size_t>(y - ry0) * rw + (ix0 - rx0)) * itemsize;
                        std::memcpy(dp, sp, row_bytes);
                    }
                } else if (itemsize == 4) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_base);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_base);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint32_t* sp = s32 + static_cast<size_t>(y - ty0) * tw + (ix0 - tx0);
                        uint32_t* dp = d32 + static_cast<size_t>(y - ry0) * rw + (ix0 - rx0);
                        for (int32_t k = 0; k < copy_w; ++k) {
                            dp[k] = bswap32(sp[k]);
                        }
                    }
                } else if (itemsize == 2) {
                    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src_base);
                    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst_base);
                    for (int32_t y = iy0; y < iy1; ++y) {
                        const uint16_t* sp = s16 + static_cast<size_t>(y - ty0) * tw + (ix0 - tx0);
                        uint16_t* dp = d16 + static_cast<size_t>(y - ry0) * rw + (ix0 - rx0);
                        for (int32_t k = 0; k < copy_w; ++k) {
                            dp[k] = bswap16(sp[k]);
                        }
                    }
                } else {
                    return -1;
                }
            }
        }
        return 0;
    };

    if (n_req < 128) {
        return stitch_range(0, n_req);
    }
    int32_t nt = std::min<int32_t>(8, (n_req + 127) / 128);
    std::vector<std::thread> threads;
    std::atomic<int32_t> err{0};
    threads.reserve(static_cast<size_t>(nt));
    int32_t chunk = (n_req + nt - 1) / nt;
    for (int32_t t = 0; t < nt; ++t) {
        int32_t a = t * chunk;
        int32_t b = std::min<int32_t>(n_req, a + chunk);
        if (a >= b) break;
        threads.emplace_back([&, a, b]() {
            int32_t rc = stitch_range(a, b);
            if (rc != 0) err.store(rc, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    return err.load();
}

}  // extern "C"
