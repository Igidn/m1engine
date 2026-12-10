"""Streaming GGUF header reader and tensor inventory.

The reader parses only the header, the metadata key/value table, and
the tensor table of a GGUF file.  Tensor payload bytes are never read,
so a file may be inventoried even when its payloads are absent.

GGUF dimensions are stored innermost-first: the first stored dimension
is the fastest-varying one.  ``TensorInfo.dims`` keeps that stored
order, while ``TensorInfo.shape`` is the reversed (outermost-first)
shape, i.e. how frameworks usually describe a matrix as
``[rows, cols]``.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .quant_types import GGUFError, quant_block_size, quant_name

__all__ = [
    "GGUFError",
    "GGUFReader",
    "GGUFMeta",
    "TensorInfo",
    "ShardSet",
    "read_shard",
    "read_all",
    "inventory",
    "architecture_summary",
    "MAX_STRING_LENGTH",
    "MAX_DIMS",
]

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 8
# Strings longer than this are rejected instead of being allocated.
MAX_STRING_LENGTH = 16 * 1024 * 1024
# GGUF tensors have at most four dimensions.
MAX_DIMS = 4

# Metadata value type id -> (struct code, size in bytes).
_VALUE_TYPES: dict[int, tuple[str, int]] = {
    0: ("B", 1),  # UINT8
    1: ("b", 1),  # INT8
    2: ("H", 2),  # UINT16
    3: ("h", 2),  # INT16
    4: ("I", 4),  # UINT32
    5: ("i", 4),  # INT32
    6: ("f", 4),  # FLOAT32
    7: ("?", 1),  # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9


@dataclass(frozen=True)
class TensorInfo:
    """One tensor table entry plus its computed payload size.

    ``dims`` are the dimensions exactly as stored in the file
    (innermost-first); ``shape`` is ``reversed(dims)``
    (outermost-first).  ``file_offset`` is the absolute offset of the
    payload inside its shard file: the shard's data start plus the
    relative offset stored in the tensor table.  ``byte_size`` is the
    payload size computed from ``n_elements`` and the quant block size.
    """

    name: str
    quant: str
    quant_id: int
    dims: tuple[int, ...]
    shape: tuple[int, ...]
    n_elements: int
    byte_size: int
    file_offset: int
    relative_offset: int = 0
    shard_index: int = 0
    shard_path: str | None = None

    @property
    def bytes(self) -> int:
        """Alias for ``byte_size``."""
        return self.byte_size


@dataclass
class GGUFMeta:
    """Parsed header of one shard: metadata plus its tensor table."""

    version: int
    tensor_count: int
    metadata_kv_count: int
    alignment: int
    data_offset: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    path: str = ""
    shard_index: int = 0

    @property
    def shard_path(self) -> str:
        return self.path

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_size for t in self.tensors)

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.metadata[key]

    def __contains__(self, key: object) -> bool:
        return key in self.metadata


class _Reader:
    """Bounds-checked little-endian cursor over one shard file."""

    def __init__(self, f, path: str, file_size: int) -> None:
        self._f = f
        self.path = path
        self.file_size = file_size
        self.pos = 0

    def remaining(self) -> int:
        return self.file_size - self.pos

    def read(self, n: int, what: str) -> bytes:
        if n < 0:
            raise GGUFError(f"{self.path}: negative read of {n} bytes for {what}")
        data = self._f.read(n)
        if len(data) < n:
            raise GGUFError(
                f"{self.path}: truncated file while reading {what}: "
                f"wanted {n} bytes at offset {self.pos}, got {len(data)}"
            )
        self.pos += n
        return data

    def unpack(self, fmt: str, what: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size, what))[0]

    def u32(self, what: str) -> int:
        return self.unpack("<I", what)

    def u64(self, what: str) -> int:
        return self.unpack("<Q", what)

    def string(self, what: str) -> str:
        length = self.u64(f"{what} string length")
        if length > MAX_STRING_LENGTH:
            raise GGUFError(
                f"{self.path}: {what} string length {length} exceeds limit {MAX_STRING_LENGTH}"
            )
        if length > self.remaining():
            raise GGUFError(
                f"{self.path}: truncated file while reading {what}: "
                f"declared string length {length} at offset {self.pos} "
                f"exceeds remaining {self.remaining()} bytes"
            )
        raw = self.read(length, what)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError(f"{self.path}: invalid UTF-8 in {what}: {exc}") from exc

    def value(self, what: str):
        type_id = self.u32(f"{what} value type")
        return self.value_of_type(type_id, what)

    def value_of_type(self, type_id: int, what: str):
        if type_id == _STRING_TYPE:
            return self.string(what)
        if type_id == _ARRAY_TYPE:
            return self.array(what)
        info = _VALUE_TYPES.get(type_id)
        if info is None:
            raise GGUFError(f"{self.path}: unknown metadata value type {type_id} for {what}")
        code, size = info
        return struct.unpack(f"<{code}", self.read(size, what))[0]

    def array(self, what: str) -> list:
        elem_type = self.u32(f"{what} array element type")
        if elem_type == _ARRAY_TYPE:
            raise GGUFError(f"{self.path}: nested arrays are not supported for {what}")
        if elem_type != _STRING_TYPE and elem_type not in _VALUE_TYPES:
            raise GGUFError(
                f"{self.path}: unknown metadata array element type {elem_type} for {what}"
            )
        length = self.u64(f"{what} array length")
        if elem_type == _STRING_TYPE:
            return [self.string(f"{what}[{i}]") for i in range(length)]
        code, size = _VALUE_TYPES[elem_type]
        total = length * size
        if total > self.remaining():
            raise GGUFError(
                f"{self.path}: truncated file while reading {what}: "
                f"array of {length} elements ({total} bytes) at offset {self.pos} "
                f"exceeds remaining {self.remaining()} bytes"
            )
        raw = self.read(total, what)
        if length == 0:
            return []
        return list(struct.unpack(f"<{length}{code}", raw))


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def read_shard(path: str | os.PathLike) -> GGUFMeta:
    """Parse the header, metadata, and tensor table of one shard.

    Tensor payloads are never read.  Raises GGUFError on bad magic,
    an unsupported version, truncation, an unknown metadata value
    type, an unknown quant type, a duplicate tensor name, or a
    dimension count above the supported maximum.
    """
    path_str = str(path)
    try:
        f = open(path, "rb")
    except OSError as exc:
        raise GGUFError(f"{path_str}: cannot open file: {exc}") from exc
    with f:
        try:
            file_size = os.fstat(f.fileno()).st_size
        except OSError as exc:
            raise GGUFError(f"{path_str}: cannot stat file: {exc}") from exc
        r = _Reader(f, path_str, file_size)

        magic = r.read(4, "file magic")
        if magic != MAGIC:
            raise GGUFError(f"{path_str}: bad magic {magic!r}, expected {MAGIC!r}")
        version = r.u32("GGUF version")
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError(
                f"{path_str}: unsupported GGUF version {version}, "
                f"supported versions are {list(SUPPORTED_VERSIONS)}"
            )
        tensor_count = r.u64("tensor count")
        metadata_kv_count = r.u64("metadata kv count")

        metadata: dict[str, Any] = {}
        for i in range(metadata_kv_count):
            key = r.string(f"metadata key {i}")
            metadata[key] = r.value(f"metadata value for key {key!r}")

        alignment = _metadata_alignment(metadata, path_str)

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        seen: set[str] = set()
        for i in range(tensor_count):
            name = r.string(f"tensor {i} name")
            if name in seen:
                raise GGUFError(f"{path_str}: duplicate tensor name {name!r}")
            seen.add(name)
            n_dims = r.u32(f"tensor {name!r} dimension count")
            if n_dims > MAX_DIMS:
                raise GGUFError(
                    f"{path_str}: tensor {name!r} has n_dims={n_dims}, maximum is {MAX_DIMS}"
                )
            dims = tuple(r.u64(f"tensor {name!r} dimension {d}") for d in range(n_dims))
            quant_id_value = r.u32(f"tensor {name!r} quant type")
            rel_offset = r.u64(f"tensor {name!r} offset")
            raw_tensors.append((name, dims, quant_id_value, rel_offset))

        data_offset = _align_up(r.pos, alignment)

    tensors: list[TensorInfo] = []
    for name, dims, quant_id_value, rel_offset in raw_tensors:
        try:
            qname = quant_name(quant_id_value)
            block_elems, block_bytes = quant_block_size(quant_id_value)
        except GGUFError as exc:
            raise GGUFError(f"{path_str}: tensor {name!r}: {exc}") from exc
        n_elements = 1
        for d in dims:
            n_elements *= d
        if n_elements % block_elems != 0:
            raise GGUFError(
                f"{path_str}: tensor {name!r} has {n_elements} elements, "
                f"not divisible by quant block size {block_elems} for {qname}"
            )
        byte_size = n_elements // block_elems * block_bytes
        tensors.append(
            TensorInfo(
                name=name,
                quant=qname,
                quant_id=quant_id_value,
                dims=dims,
                shape=tuple(reversed(dims)),
                n_elements=n_elements,
                byte_size=byte_size,
                file_offset=data_offset + rel_offset,
                relative_offset=rel_offset,
                shard_index=0,
                shard_path=path_str,
            )
        )

    return GGUFMeta(
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=metadata_kv_count,
        alignment=alignment,
        data_offset=data_offset,
        metadata=metadata,
        tensors=tensors,
        path=path_str,
        shard_index=0,
    )


def _metadata_alignment(metadata: Mapping[str, Any], path_str: str) -> int:
    value = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if isinstance(value, bool) or not isinstance(value, int):
        raise GGUFError(
            f"{path_str}: general.alignment must be an int, got {type(value).__name__}: {value!r}"
        )
    if value <= 0 or (value & (value - 1)) != 0:
        raise GGUFError(
            f"{path_str}: general.alignment must be a positive power of two, got {value}"
        )
    return value


def _find_key(metadata: Mapping[str, Any], *suffixes: str) -> Any:
    """Find a metadata value by exact key, then by dotted suffix."""
    for suffix in suffixes:
        if suffix in metadata:
            return metadata[suffix]
    for suffix in suffixes:
        dotted = "." + suffix
        for key in sorted(metadata):
            if key.endswith(dotted):
                return metadata[key]
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def architecture_summary(
    metadata: Mapping[str, Any], tensors: Sequence[TensorInfo] = ()
) -> dict[str, Any]:
    """Extract the architecture scalars the offline packer consumes.

    Keys are looked up under the file's architecture prefix
    (``general.architecture``) first, then by dotted suffix, so both
    ``"<arch>.block_count"`` and any other ``"*.block_count"`` are
    found.  Missing values are reported as ``None``, never invented.

    Layer-kind counts come from the per-layer pattern arrays when
    present.  ``"<arch>.attention.recurrent_layers"`` is a boolean list
    whose true entries are recurrent (DeltaNet) layers; the trunk
    entries that are not recurrent are full-attention layers.
    ``"<arch>.attention.compress_ratios"`` (nonzero marks a compressed
    attention layer) is the fallback.  The last
    ``"<arch>.nextn_predict_layers"`` blocks are prediction (MTP)
    blocks rather than trunk layers, so they are excluded from both
    counts: with 41 blocks and 1 prediction block, the trunk pattern
    is the first 40 entries.
    """
    arch = metadata.get("general.architecture")
    prefix = f"{arch}." if isinstance(arch, str) and arch else ""

    def find(suffix: str):
        return _find_key(metadata, prefix + suffix, suffix)

    block_count = _as_int(find("block_count"))
    expert_count = _as_int(find("expert_count"))
    active_experts = _as_int(find("expert_used_count"))
    if active_experts is None:
        active_experts = _as_int(find("active_experts"))
    if active_experts is None:
        active_experts = _as_int(find("experts_used"))
    q_heads = _as_int(find("attention.head_count"))
    kv_heads = _as_int(find("attention.head_count_kv"))
    head_dim = _as_int(find("attention.key_length"))
    if head_dim is None:
        head_dim = _as_int(find("attention.value_length"))
    if head_dim is None:
        head_dim = _as_int(find("head_dim"))
    split_count = _as_int(find("split.count"))

    vocab_size: int | None = None
    tokens = _find_key(metadata, "tokenizer.ggml.tokens")
    if isinstance(tokens, list):
        vocab_size = len(tokens)
    if vocab_size is None:
        token_types = _find_key(metadata, "tokenizer.ggml.token_type")
        if isinstance(token_types, list):
            vocab_size = len(token_types)
    if vocab_size is None:
        for t in tensors:
            if t.name in ("token_embd.weight", "output.weight") and len(t.shape) >= 1:
                vocab_size = t.shape[0]
                break

    nextn = _as_int(find("nextn_predict_layers")) or 0
    if block_count is not None and 0 <= nextn <= block_count:
        trunk = block_count - nextn
    else:
        trunk = None

    qsa_layers: int | None = None
    deltanet_layers: int | None = None
    recurrent = find("attention.recurrent_layers")
    if isinstance(recurrent, list) and recurrent:
        entries = recurrent[:trunk] if trunk is not None else recurrent
        deltanet_layers = sum(1 for v in entries if v)
        qsa_layers = sum(1 for v in entries if not v)
    else:
        ratios = find("attention.compress_ratios")
        if isinstance(ratios, list) and ratios:
            entries = ratios[:trunk] if trunk is not None else ratios
            qsa_layers = sum(1 for v in entries if v)
            deltanet_layers = sum(1 for v in entries if not v)

    return {
        "active_experts": active_experts,
        "block_count": block_count,
        "deltanet_layers": deltanet_layers,
        "expert_count": expert_count,
        "head_dim": head_dim,
        "kv_heads": kv_heads,
        "q_heads": q_heads,
        "qsa_layers": qsa_layers,
        "split_count": split_count,
        "vocab_size": vocab_size,
    }


@dataclass
class ShardSet:
    """An ordered set of shards with merged metadata and all tensors."""

    shards: list[GGUFMeta]
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)

    @property
    def tensor_count_total(self) -> int:
        return len(self.tensors)

    @property
    def total_tensors(self) -> int:
        return len(self.tensors)

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_size for t in self.tensors)

    def summary(self) -> dict[str, Any]:
        return architecture_summary(self.metadata, self.tensors)

    @property
    def metadata_summary(self) -> dict[str, Any]:
        return self.summary()

    @property
    def architecture(self) -> dict[str, Any]:
        return self.summary()

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)


def _ordered_metas(metas: list[GGUFMeta], expected_count: int | None, source: str) -> list[GGUFMeta]:
    """Validate split metadata and return metas in shard order."""
    split_nos: list[int | None] = []
    for meta in metas:
        no = meta.metadata.get("split.no")
        count = meta.metadata.get("split.count")
        if isinstance(count, bool) or not isinstance(count, int):
            count = None
        if count is not None and expected_count is not None and count != expected_count:
            raise GGUFError(
                f"{meta.path}: split.count={count} does not match "
                f"number of shards given ({expected_count})"
            )
        if isinstance(no, bool) or not isinstance(no, int):
            no = None
        split_nos.append(no)

    present = [n for n in split_nos if n is not None]
    if present and len(present) != len(metas):
        raise GGUFError(f"{source}: some shards carry split.no and others do not")
    if present:
        if len(set(present)) != len(present):
            raise GGUFError(f"{source}: duplicate split.no values {sorted(present)}")
        order = sorted(range(len(metas)), key=lambda i: split_nos[i])
    else:
        order = sorted(range(len(metas)), key=lambda i: (os.path.basename(metas[i].path), metas[i].path))
    return [metas[i] for i in order]


def _build_shard_set(ordered: list[GGUFMeta]) -> ShardSet:
    merged: dict[str, Any] = {}
    all_tensors: list[TensorInfo] = []
    for index, meta in enumerate(ordered):
        meta.shard_index = index
        meta.tensors = [
            replace(t, shard_index=index, shard_path=meta.path) for t in meta.tensors
        ]
        for key, value in meta.metadata.items():
            if key not in merged:
                merged[key] = value
        all_tensors.extend(meta.tensors)
    return ShardSet(shards=ordered, metadata=merged, tensors=all_tensors)


def read_all(paths: Sequence[str | os.PathLike]) -> ShardSet:
    """Read every shard header and return them as an ordered ShardSet.

    Shards are ordered by ``split.no`` when every shard carries it
    (``split.count`` must then equal the number of shards given and
    the ``split.no`` values must be unique); otherwise shards are
    ordered by filename.
    """
    path_list = list(paths)
    if not path_list:
        raise GGUFError("read_all: no shard paths given")
    metas = [read_shard(p) for p in path_list]
    ordered = _ordered_metas(metas, len(path_list), "read_all")
    return _build_shard_set(ordered)


def _coerce_shard_set(shards_or_set) -> ShardSet:
    if isinstance(shards_or_set, ShardSet):
        return shards_or_set
    if isinstance(shards_or_set, GGUFMeta):
        return _build_shard_set([shards_or_set])
    if isinstance(shards_or_set, (str, os.PathLike)):
        return read_all([shards_or_set])
    items = list(shards_or_set)
    if not items:
        raise GGUFError("inventory: no shards given")
    if all(isinstance(i, GGUFMeta) for i in items):
        ordered = _ordered_metas(items, len(items), "inventory")
        return _build_shard_set(ordered)
    if all(isinstance(i, (str, os.PathLike)) for i in items):
        return read_all(items)
    raise GGUFError("inventory: expected a ShardSet, GGUFMeta, path, or sequence of paths/GGUFMeta")


def inventory(shards_or_set) -> dict[str, Any]:
    """Build a JSON-serializable inventory for a shard set.

    Accepts a ShardSet, a single GGUFMeta, a single path, or a
    sequence of paths / GGUFMeta.  Shard paths are reported by
    basename for portability across machines.  Large metadata arrays
    are never dumped: only the architecture summary scalars and the
    per-tensor table appear in the result.
    """
    shard_set = _coerce_shard_set(shards_or_set)
    shards_out = []
    for meta in shard_set.shards:
        split_no = meta.metadata.get("split.no")
        if isinstance(split_no, bool) or not isinstance(split_no, int):
            split_no = None
        shards_out.append(
            {
                "path": os.path.basename(meta.path) if meta.path else "",
                "split_no": split_no,
                "tensor_count": len(meta.tensors),
                "tensors": [
                    {
                        "name": t.name,
                        "quant": t.quant,
                        "shape": list(t.shape),
                        "n_elements": t.n_elements,
                        "bytes": t.byte_size,
                        "file_offset": t.file_offset,
                        "shard_index": t.shard_index,
                    }
                    for t in meta.tensors
                ],
                "total_bytes": sum(t.byte_size for t in meta.tensors),
            }
        )
    return {
        "metadata_summary": shard_set.summary(),
        "shards": shards_out,
        "tensor_count_total": shard_set.tensor_count_total,
        "total_bytes": shard_set.total_bytes,
    }


class GGUFReader:
    """Header-only reader for one shard file.

    ``GGUFReader(path)`` parses the header, metadata, and tensor table
    immediately (exactly like :func:`read_shard`) and exposes them as
    ``version``, ``tensor_count``, ``metadata_kv_count``,
    ``alignment``, ``data_offset``, ``metadata``, ``tensors``, and
    ``path``; the full result is also available as ``.meta``.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.meta: GGUFMeta = read_shard(path)
        self.path = self.meta.path
        self.version = self.meta.version
        self.tensor_count = self.meta.tensor_count
        self.metadata_kv_count = self.meta.metadata_kv_count
        self.alignment = self.meta.alignment
        self.data_offset = self.meta.data_offset
        self.metadata = self.meta.metadata
        self.tensors = self.meta.tensors

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.metadata[key]

    def __contains__(self, key: object) -> bool:
        return key in self.metadata
