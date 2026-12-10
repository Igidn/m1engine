"""Tools for parsing GGUF shards and packing runtime bundles."""

from .gguf_reader import (
    GGUFError,
    GGUFReader,
    GGUFMeta,
    ShardSet,
    TensorInfo,
    architecture_summary,
    inventory,
    read_all,
    read_shard,
)
from .layout import (
    ExpertRecord,
    PackError,
    PackPlan,
    TensorClass,
    build_plan,
)
from .manifest import BundleManifest, read_manifest, write_manifest
from .pack import pack, verify
from .quant_types import QUANT_TYPES, quant_block_size, quant_name

__all__ = [
    "GGUFReader",
    "GGUFMeta",
    "TensorInfo",
    "ShardSet",
    "read_shard",
    "read_all",
    "inventory",
    "architecture_summary",
    "QUANT_TYPES",
    "quant_name",
    "quant_block_size",
    "GGUFError",
    "TensorClass",
    "PackPlan",
    "ExpertRecord",
    "BundleManifest",
    "build_plan",
    "pack",
    "verify",
    "write_manifest",
    "read_manifest",
    "PackError",
]
