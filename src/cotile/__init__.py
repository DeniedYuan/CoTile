"""CoTile: Read-optimized lossless multi-channel storage layer for batched sub-image extraction."""
from .codecs import (
    DEFAULT_GROUP_TILES_CANDIDATES,
    DEFAULT_GROUP_TILES_META_CAP,
    DEFAULT_GROUP_TILES_SAMPLE_RATIO,
    auto_select_group_tiles,
    decode_tile,
    encode_array,
    encode_pcodec_inline,
    encode_pcodec_shared,
)
from .container import (
    CONTAINER_EXT,
    MAGIC_ACO_LEGACY,
    MAGIC_CTILE,
    ContainerIndex,
    read_container_index,
    write_multiband_container,
)
from .engine import CoTileArchive
from .layouts import LAYOUT_REGISTRY, MultiChannelLayout
from .parallel_decode import (
    SharedMemoryDecodePool,
    get_shared_decode_pool,
    native_decode_available,
    shutdown_shared_decode_pool,
)
from .planner import (
    DeviceCostModel,
    IOConfig,
    calibrate_device_gap_threshold,
    coalesce_ranges,
    load_io_config,
)
from .verify import bits_equal

__all__ = [
    "CONTAINER_EXT",
    "DEFAULT_GROUP_TILES_CANDIDATES",
    "DEFAULT_GROUP_TILES_META_CAP",
    "DEFAULT_GROUP_TILES_SAMPLE_RATIO",
    "MAGIC_ACO_LEGACY",
    "MAGIC_CTILE",
    "ContainerIndex",
    "CoTileArchive",
    "DeviceCostModel",
    "IOConfig",
    "LAYOUT_REGISTRY",
    "MultiChannelLayout",
    "SharedMemoryDecodePool",
    "auto_select_group_tiles",
    "bits_equal",
    "calibrate_device_gap_threshold",
    "coalesce_ranges",
    "decode_tile",
    "encode_array",
    "encode_pcodec_inline",
    "encode_pcodec_shared",
    "get_shared_decode_pool",
    "load_io_config",
    "native_decode_available",
    "read_container_index",
    "shutdown_shared_decode_pool",
    "write_multiband_container",
]
