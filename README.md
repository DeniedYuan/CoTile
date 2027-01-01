# CoTile

**CoTile: A Read-Optimized Storage Layer for Batched Lossless Scientific Sub-Image Extraction**

CoTile is a read-optimized, bit-exact lossless multi-channel storage layer (`.ctile`) and native C++ batch execution engine designed for cold-cache high-capacity storage (HDD RAID arrays and HPC parallel file systems such as Lustre). It decouples logical decompression granularity from physical read granularity via four coordinated components:

1. **Co-located Hilbert Layout (`src/cotile/layouts.py`, Section 3.2):** Packs aligned channels at each grid coordinate into multi-channel groups (default `32x32` tiles) ordered along a global 2D Hilbert curve.
2. **Shared-Metadata Paged Lossless Compression (`src/cotile/codecs.py`, `src/cotile/container.py`, Section 3.3):** Encodes `s x s`-tile super-tiles via `pcodec`'s `exact_page_sizes` API (auto-selecting `s` via 10% sampling under an 8% `ChunkMeta` share cap), stores header-free compressed pages in the container body, and places `shared_blob` plus a 17 B/tile flat index in the footer for `O(1)` single-tile bit-exact decoding.
3. **Threshold-Calibrated Range Coalescing (`src/cotile/planner.py`, Section 3.4):** Merges sorted hit tiles with `gap <= tau` using either the seek-versus-bridge cost model (`tau = t_pos * B_bridge`, e.g., ~149 KiB on 4-disk HDD RAID5 at `QD=16`) or the offline mixed-gap cold-read probe (`cotile calibrate`), paired with cost-based per-container scan fallback.
4. **Zero-Copy Double-Buffered Pipeline (`src/cotile/parallel_decode.py`, `src/cotile/engine.py`, `native/`, Section 3.5):** Partitions batches into container-mixed waves (`container_wave_size=8`), prefetches waves with C++ batched `pread` into alternating anonymous `MAP_SHARED` slots (`S0`/`S1`, default 1,568 MiB total slab; configurable via `COTILE_SHM_SLOT_MIB`), and overlaps I/O with a persistent forked C++ worker pool (atomic micro-batch work-stealing, spin-then-`futex` sleep, 4,096-entry FIFO `ChunkDecompressor` cache, and C++ cutout stitching).

*(Optional extensions included in the codebase beyond the default paper configuration: `shifted_seam_hilbert_bundle`, `morton_bundle`, `row_major_bundle` layouts, and `bshuf_zstd` fallback for 8-bit arrays.)*

## Repository Layout

```text
.
├── LICENSE
├── pyproject.toml
├── native/
│   ├── Makefile                # Builds libcotile_io.so, libfadvise_hook.so, _cotile_pco_fast*.so (x86_64 & aarch64)
│   ├── cotile_io_engine.cpp    # Parallel batched pread, CSR ROI mapper, and native cutout stitcher
│   ├── cotile_pco_fast.cpp     # Persistent MAP_SHARED decode worker pool (pcodec_shared, pcodec_inline, bshuf_zstd)
│   └── fadvise_hook.c          # LD_PRELOAD helper for uniform POSIX_FADV_RANDOM cold-cache benchmarks
├── src/cotile/
│   ├── container.py            # .ctile binary container reader/writer (32 B header + payload + footer/17 B index)
│   ├── layouts.py              # Co-located Hilbert, band-separated, Morton, and row-major layouts
│   ├── codecs.py               # Shared-metadata paged pcodec, inline pcodec, 10% auto super-tile selector
│   ├── planner.py              # DeviceCostModel, range coalescing, cost-based scan fallback, mixed-gap calibrator
│   ├── native_io.py            # ctypes wrapper for libcotile_io.so (batched pread + C++ stitch)
│   ├── parallel_decode.py      # SharedMemoryDecodePool (double-buffered S0/S1 MAP_SHARED arena + worker pool)
│   ├── engine.py               # High-level ingest and double-buffered wave query engine (CoTileArchive)
│   ├── verify.py               # Bit-exact verification (IEEE 754 NaN payloads, -0.0, +/-Inf, subnormals)
│   └── cli.py                  # CLI entrypoints (`cotile info`, `cotile calibrate`)
├── benchmarks/
│   └── bench_cutout.py         # End-to-end cutout benchmark, leave-one-out ablation, and optional HDF5/Zarr v3 runner
└── tests/
    └── test_cotile.py          # Bit-exact round-trip, SHM wave pipeline, layout, codec, and planner tests
```

## Build and Test (Linux x86_64 & aarch64)

```bash
# 1. Install Python package and test dependencies
pip install -e ".[dev]"

# 2. Build native C++17 extensions (libcotile_io.so, libfadvise_hook.so, _cotile_pco_fast*.so)
make -C native PYTHON=python3

# 3. Run unit tests (set COTILE_SHM_SLOT_MIB=32 on memory-constrained CI hosts)
COTILE_SHM_SLOT_MIB=32 pytest -q
```

## Quickstart

### Python API

```python
from pathlib import Path
import numpy as np
from cotile import CoTileArchive, IOConfig

img_g = np.random.randn(2048, 2048).astype(np.float32)
img_r = np.random.randn(2048, 2048).astype(np.float32)

# Build a .ctile archive with 32x32 tiles, co-located Hilbert layout, and 10% auto super-tile sizing
CoTileArchive.ingest_arrays(
    [("field0", [("g", img_g), ("r", img_r)])],
    Path("./archive"),
    tile_px=32,
    layout="hilbert_bundle",
    group_tiles="auto",
    verify_lossless=True,
)

# Query a batch of multi-channel cutouts using the double-buffered MAP_SHARED pipeline
with CoTileArchive.open(Path("./archive")) as arch:
    cutouts = arch.query_batch(
        [("field0", (100, 200, 356, 456))],
        io_config=IOConfig(gap_bridge_mode="adaptive_cost", qd=16, decode_threads=16),
    )
    print(arch.last_batch_stats)
```

### Offline Device Calibration (`cotile calibrate`)

Run the mixed-gap cold-read probe on the target storage mount to generate a hardware-calibrated threshold JSON:

```bash
cotile calibrate --probe-target /path/to/target_storage --region-mib 128 --qd 16 --repeats 3 --out device_calib.json
```

### Benchmark and Leave-One-Out Ablation

Run the self-contained benchmark and leave-one-out ablation runner (`cotile_default`, `no_layout`, `no_shared_meta`, `no_coalesce`, `no_pipe_16thr`, `no_pipe_1thr`), optionally including `HDF5 (t64)` and `Zarr v3 (t64)` (`pip install -e ".[bench]"`):

```bash
python3 benchmarks/bench_cutout.py \
  --work-dir /path/to/storage_scratch \
  --n-containers 16 \
  --shape 1024 1024 \
  --channels 4 \
  --n-queries 4000 \
  --repeats 3 \
  --compare-baselines
```

To enforce uniform `POSIX_FADV_RANDOM` (disabling kernel readahead across all baselines) during cold-cache HDD runs, preload `libfadvise_hook.so`:

```bash
LD_PRELOAD=./native/build/libfadvise_hook.so \
COTILE_FORCE_FADVISE=random \
COTILE_FADVISE_PREFIX=/path/to/storage_scratch \
python3 benchmarks/bench_cutout.py --work-dir /path/to/storage_scratch --compare-baselines
```

## Public Scientific Datasets Used in the Paper

All six datasets evaluated in the paper are publicly available scientific archives:

| Workload | Domain / Archive | Data Type | Public Source |
| :--- | :--- | :--- | :--- |
| `S2D`, `SAME` | DESI Legacy Imaging Surveys (`legacy4b`, 4-band coadd bricks) | `float32` | [NOIRLab Legacy Surveys Data Release](https://www.legacysurvey.org/dr10/files/) |
| `D2S` | Sloan Digital Sky Survey (`sdss5b`, 5-band `ugriz` frames) | `float32` | [SDSS Science Archive Server (DR17)](https://data.sdss.org/sas/dr17/) |
| `COVID-CT` | Thoracic CT volumes (4-slice slabs) | `int16` | [MIDRC-RICORD / TCIA COVID-19 CT](https://www.cancerimagingarchive.net/) |
| `CellPainting` | 8-channel fluorescence microscopy FOVs | `uint16` | [JUMP Cell Painting / Broad Bioimage Benchmark Collection](https://broadinstitute.github.io/jump-cellpainting/) |
| `GOES-16` | GOES-16 ABI L1b 10-band infrared full-disk scans | `int16` | [NOAA Open Data Dissemination (AWS `noaa-goes16`)](https://registry.opendata.aws/noaa-goes/) |

For each dataset, convert aligned multi-channel 2D fields into `(field_id, [(band_name, array_2d), ...])` tuples and ingest via `CoTileArchive.ingest_arrays(...)`. Before cold-cache timing passes on HDD arrays, flush OS page caches (e.g., `POSIX_FADV_DONTNEED` plus a 2 GiB sequential scrub on the target array) and use `libfadvise_hook.so` to disable kernel readahead uniformly across all systems.

## License

MIT License (see [LICENSE](LICENSE)).
