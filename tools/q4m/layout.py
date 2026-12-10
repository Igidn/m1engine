"""On-disk layout of a packed bundle.

A bundle is a directory of four binary files plus ``manifest.json``
(see :mod:`tools.q4m.manifest` for the manifest schema).  All offsets
inside the bundle files are absolute from the start of their file and
every tensor or expert record starts at an offset aligned to
``PAGE_SIZE`` (4096 bytes); the bytes between the end of one payload
and the next aligned start are zero padding.

Files:

``core_resident.bin``
    Every non-expert, non-PLE tensor stored whole, sequentially in
    source order, each starting at a 4 KiB-aligned offset.  This holds
    the embeddings, the output (LM head) tensor, attention and
    DeltaNet (SSM) projections, indexer tensors, HC tensors, routers,
    shared experts, ordinary norms, all tensors of the prediction
    (MTP/nextn) block including its stacked routed experts stored
    whole, and any Rope/Other tensors.

``experts_4k.bin``
    Only the routed experts of the trunk layers, one record per
    (layer, expert).  Each source stacked tensor
    (``blk.{i}.ffn_gate_exps.weight`` and its up/down counterparts)
    has shape ``(expert_count, ...)`` with the expert axis outermost;
    slicing it along that axis gives one slice per expert.  A record
    is its gate slice, then its up slice, then its down slice,
    concatenated in that fixed order, zero-padded up to a multiple of
    4096 bytes.  Records are stored layer-major (layer ascending,
    then expert ascending) at cumulative padded offsets; there is no
    uniform stride because slice sizes vary between layers.

``expert_index.bin``
    One fixed-size binary record per routed trunk expert, in the same
    layer-major order as ``experts_4k.bin``.  See ``RECORD_FORMAT``.

``engram_ple.bin``
    The per-layer embedding table page-packed: rows of
    ``PLE_ROW_BYTES`` (72) bytes, ``ROWS_PER_PAGE`` (56) rows per
    4096-byte page, row ``r`` at ``ple_row_offset(r)``.  The file size
    is ``ceil(rows / ROWS_PER_PAGE) * PAGE_SIZE``; the tail of the
    last page is zero padding.

Expert index record (24 bytes, little-endian, ``<QIHHHHI``)::

    offset      u64   absolute offset of the record in experts_4k.bin
    bytes       u32   padded record length in experts_4k.bin
    quant_type  u16   engine quant enum value (see ENGINE_QUANT_BY_NAME)
    flags       u16   currently always 0 for routed trunk experts
    layer       u16   trunk layer index
    expert      u16   expert index within the layer
    reserved    u32   always 0

The quant quirk: in real shards the gate, up and down slices of one
expert do not share a quant type, and the combination varies by
layer (for example gate IQ2_XXS / up IQ2_XXS / down IQ2_XS in some
layers and gate IQ2_XS / up IQ2_S / down IQ2_S in others).  A single
``quant_type`` field therefore cannot describe all three slices.
By definition here ``quant_type`` holds the *gate* slice's quant as
an engine enum value; it is the quant of ``manifest.json``'s per
-expert ``"quant"`` field too.  The up and down quants, and each
slice's byte length, are recorded per expert in the manifest
(``up_quant``, ``down_quant``, ``gate_bytes``, ``up_bytes``,
``down_bytes``), so a reader never needs the source shards to locate
or interpret any slice.  A quant with no engine enum value is a hard
error at plan time rather than a silent ``Unknown``.

Stacked-tensor entries in ``manifest.json``'s ``tensors`` list: that
list has one entry per *source* tensor.  For a stacked trunk-expert
tensor the slices are interleaved with the other two roles inside
``experts_4k.bin``, so no single contiguous region describes the
source tensor.  The entry therefore points at expert 0's slice of
that tensor (``offset`` = start of that slice inside expert 0's
record, ``bytes`` = one slice's length) and carries
``stacked_experts`` plus ``slice_bytes`` and
``slice_offset_in_record``.  Every other expert's slice lives at
``experts[e].offset + slice_offset_in_record``; the ``experts`` list
is the source of truth for ``experts_4k.bin`` addressing.  This keeps
exactly one entry per source tensor while making every byte
re-derivable from the manifest alone.

Classification assigns each source tensor to exactly one class:
``Ple`` (the page-packed embedding table), ``Mtp`` (prediction-block
tensors, stored whole in ``core_resident.bin``), ``Expert`` (trunk
routed-expert stacked tensors), ``Rope`` (rope/freqs constants),
``Resident`` (everything else that is a known trunk or global
tensor), or ``Other`` (anything unrecognized).  See
:func:`classify_tensor` for the exact rules; :func:`build_plan`
reports per-class counts so unexpected ``Other`` tensors are visible.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .gguf_reader import ShardSet, TensorInfo, architecture_summary, read_all
from .quant_types import quant_block_size

__all__ = [
    "PackError",
    "TensorClass",
    "ExpertRecord",
    "TensorPlan",
    "PackPlan",
    "PAGE_SIZE",
    "CORE_RESIDENT_FILE",
    "EXPERTS_FILE",
    "EXPERT_INDEX_FILE",
    "PLE_FILE",
    "BUNDLE_FILES",
    "RECORD_FORMAT",
    "RECORD_SIZE",
    "RECORD_FIELDS",
    "ENGINE_QUANT_BY_NAME",
    "ENGINE_QUANT_NAMES",
    "PLE_ROW_BYTES",
    "PLE_ROW_ELEMS",
    "PLE_ROWS_PER_PAGE",
    "align_up",
    "engine_quant_value",
    "engine_quant_name",
    "parse_layer",
    "classify_tensor",
    "expert_role",
    "ple_row_offset",
    "ple_geometry",
    "pack_record",
    "unpack_record",
    "build_plan",
]


class PackError(ValueError):
    """Raised when a bundle cannot be planned, packed, or verified."""


PAGE_SIZE = 4096

CORE_RESIDENT_FILE = "core_resident.bin"
EXPERTS_FILE = "experts_4k.bin"
EXPERT_INDEX_FILE = "expert_index.bin"
PLE_FILE = "engram_ple.bin"
BUNDLE_FILES = (CORE_RESIDENT_FILE, EXPERTS_FILE, EXPERT_INDEX_FILE, PLE_FILE)


class TensorClass(str, Enum):
    """Where a source tensor lands in the bundle."""

    Resident = "Resident"
    Mtp = "Mtp"
    Expert = "Expert"
    Ple = "Ple"
    Rope = "Rope"
    Other = "Other"


# GGUF quant name -> engine quant enum value.  These values are the
# engine's own enumeration, unrelated to GGUF quant ids.
ENGINE_QUANT_BY_NAME = {
    "Unknown": 0,
    "IQ2_XXS": 1,
    "IQ2_XS": 2,
    "IQ2_S": 3,
    "IQ3_S": 4,
    "IQ4_XS": 5,
    "IQ4_NL": 6,
    "Q4_K": 7,
    "Q5_K": 8,
    "Q6_K": 9,
    "Q8_0": 10,
    "BF16": 11,
}
ENGINE_QUANT_NAMES = {value: name for name, value in ENGINE_QUANT_BY_NAME.items()}


def engine_quant_value(quant_name_str: str) -> int:
    """Engine enum value for a GGUF quant name.

    Raises PackError for a quant the engine enum cannot represent;
    silently using ``Unknown`` would hide a schema problem.
    """
    try:
        return ENGINE_QUANT_BY_NAME[quant_name_str]
    except KeyError:
        raise PackError(
            f"quant type {quant_name_str!r} has no engine quant enum value; "
            "refusing to pack experts of an unrepresentable quant"
        ) from None


def engine_quant_name(value: int) -> str:
    """GGUF quant name for an engine enum value. Raises PackError if unknown."""
    try:
        return ENGINE_QUANT_NAMES[value]
    except KeyError:
        raise PackError(f"unknown engine quant enum value: {value}") from None


def align_up(value: int, alignment: int = PAGE_SIZE) -> int:
    return ((value + alignment - 1) // alignment) * alignment


# --- PLE geometry -------------------------------------------------------

PLE_ROW_ELEMS = 128
PLE_ROWS_PER_PAGE = PAGE_SIZE // 72  # floor(4096 / 72) = 56
# Derived from the quant table in ple_geometry(); kept as a named
# constant because the on-disk row stride is part of the format.
PLE_ROW_BYTES = 72


def ple_row_offset(row: int) -> int:
    """Absolute offset of PLE row ``row`` inside ``engram_ple.bin``."""
    if row < 0:
        raise PackError(f"PLE row index must be non-negative, got {row}")
    page, in_page = divmod(row, PLE_ROWS_PER_PAGE)
    return page * PAGE_SIZE + in_page * PLE_ROW_BYTES


def ple_geometry(tensor: TensorInfo) -> dict[str, Any]:
    """Validate a PLE source tensor and return its page geometry.

    The tensor must be IQ4_NL with 128 elements per row, giving a
    72-byte row stride derived from the quant block table
    (128 / 32 * 18), never assumed.
    """
    if tensor.quant != "IQ4_NL":
        raise PackError(
            f"PLE tensor {tensor.name!r} must be IQ4_NL, got {tensor.quant!r}"
        )
    if len(tensor.shape) != 2:
        raise PackError(
            f"PLE tensor {tensor.name!r} must be 2-D [rows, row_elems], "
            f"got shape {list(tensor.shape)}"
        )
    rows, row_elems = tensor.shape
    if row_elems != PLE_ROW_ELEMS:
        raise PackError(
            f"PLE tensor {tensor.name!r} rows must hold {PLE_ROW_ELEMS} "
            f"elements, got {row_elems}"
        )
    elems_per_block, bytes_per_block = quant_block_size(tensor.quant)
    if row_elems % elems_per_block != 0:
        raise PackError(
            f"PLE tensor {tensor.name!r} row of {row_elems} elements is not "
            f"divisible by the {tensor.quant} block size {elems_per_block}"
        )
    row_bytes = row_elems // elems_per_block * bytes_per_block
    if row_bytes != PLE_ROW_BYTES:
        raise PackError(
            f"PLE tensor {tensor.name!r} row byte size is {row_bytes}, "
            f"expected {PLE_ROW_BYTES}"
        )
    if tensor.byte_size != rows * row_bytes:
        raise PackError(
            f"PLE tensor {tensor.name!r} byte size {tensor.byte_size} does "
            f"not match {rows} rows of {row_bytes} bytes"
        )
    pages = (rows + PLE_ROWS_PER_PAGE - 1) // PLE_ROWS_PER_PAGE if rows else 0
    return {
        "tensor": tensor.name,
        "rows": rows,
        "row_bytes": row_bytes,
        "rows_per_page": PLE_ROWS_PER_PAGE,
        "pages": pages,
        "bytes": pages * PAGE_SIZE,
    }


# --- Expert index record ------------------------------------------------

# offset u64, bytes u32, quant_type u16, flags u16, layer u16,
# expert u16, reserved u32 -- little-endian, no padding.
RECORD_FORMAT = "<QIHHHHI"
RECORD_SIZE = struct.calcsize(RECORD_FORMAT)
RECORD_FIELDS = [
    {"name": "offset", "type": "u64", "offset": 0, "bytes": 8},
    {"name": "bytes", "type": "u32", "offset": 8, "bytes": 4},
    {"name": "quant_type", "type": "u16", "offset": 12, "bytes": 2},
    {"name": "flags", "type": "u16", "offset": 14, "bytes": 2},
    {"name": "layer", "type": "u16", "offset": 16, "bytes": 2},
    {"name": "expert", "type": "u16", "offset": 18, "bytes": 2},
    {"name": "reserved", "type": "u32", "offset": 20, "bytes": 4},
]


@dataclass
class ExpertRecord:
    """One routed-expert record: index fields plus slice breakdown.

    The first seven fields are exactly the 24-byte index record.
    ``bytes`` is the padded record length.  ``quant_type`` is the
    engine enum value of the gate slice's quant.  The remaining
    fields describe the individual gate/up/down slices and are
    carried in the manifest (and used while planning/packing); they
    are not part of the binary index record.
    """

    offset: int
    bytes: int
    quant_type: int
    flags: int = 0
    layer: int = 0
    expert: int = 0
    reserved: int = 0
    gate_quant: str = ""
    up_quant: str = ""
    down_quant: str = ""
    gate_bytes: int = 0
    up_bytes: int = 0
    down_bytes: int = 0
    unpadded_bytes: int = 0

    @property
    def quant(self) -> str:
        """Gate slice quant name (the record's ``quant_type`` meaning)."""
        return self.gate_quant

    def to_bytes(self) -> bytes:
        return pack_record(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ExpertRecord":
        return unpack_record(data)


def pack_record(record: ExpertRecord) -> bytes:
    """Serialize one 24-byte expert index record (little-endian)."""
    return struct.pack(
        RECORD_FORMAT,
        record.offset,
        record.bytes,
        record.quant_type,
        record.flags,
        record.layer,
        record.expert,
        record.reserved,
    )


def unpack_record(data: bytes) -> ExpertRecord:
    """Parse one 24-byte expert index record (little-endian)."""
    if len(data) != RECORD_SIZE:
        raise PackError(
            f"expert index record must be {RECORD_SIZE} bytes, got {len(data)}"
        )
    offset, nbytes, quant_type, flags, layer, expert, reserved = struct.unpack(
        RECORD_FORMAT, data
    )
    return ExpertRecord(
        offset=offset,
        bytes=nbytes,
        quant_type=quant_type,
        flags=flags,
        layer=layer,
        expert=expert,
        reserved=reserved,
    )


# --- Classification -----------------------------------------------------

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_EXPERT_PATTERNS = {
    "gate": re.compile(r"^blk\.(\d+)\.ffn_gate_(?:exps|experts)\.weight$"),
    "up": re.compile(r"^blk\.(\d+)\.ffn_up_(?:exps|experts)\.weight$"),
    "down": re.compile(r"^blk\.(\d+)\.ffn_down_(?:exps|experts)\.weight$"),
}
_ROPE_RE = re.compile(r"rope|freqs", re.IGNORECASE)
# Global (non-blk) tensors that are resident by definition.
_KNOWN_GLOBALS = {
    "token_embd.weight",
    "output.weight",
    "output_hc_down.weight",
    "output_hc_norm.weight",
    "output_hc_up.weight",
}


def parse_layer(name: str) -> int | None:
    """Trunk/prediction block index of a ``blk.{i}.*`` name, else None."""
    match = _LAYER_RE.match(name)
    return int(match.group(1)) if match else None


def expert_role(name: str) -> str | None:
    """``"gate"``/``"up"``/``"down"`` for a stacked expert tensor, else None."""
    for role, pattern in _EXPERT_PATTERNS.items():
        if pattern.match(name):
            return role
    return None


def classify_tensor(
    name: str,
    block_count: int | None = None,
    nextn_predict_layers: int | None = None,
) -> TensorClass:
    """Classify one source tensor name.

    Rules, in order:

    1. ``Ple`` -- a global (non-``blk.``) tensor whose name contains
       ``per_layer_token_embd`` or ``engram``.  Per-layer ``ple_*``
       projection tensors inside a block are *not* PLE table tensors.
    2. ``Mtp`` -- the name contains a ``.nextn.`` segment, or its
       block index is one of the last ``nextn_predict_layers`` blocks
       (``layer >= block_count - nextn_predict_layers``).  When
       ``nextn_predict_layers`` is None (unknown), the last block is
       treated as the prediction block.
    3. ``Expert`` -- a trunk stacked routed-expert tensor
       (``blk.{i}.ffn_gate/up/down_exps.weight``, ``_experts`` spelling
       also accepted).
    4. ``Rope`` -- the name mentions rope/freqs constants.
    5. ``Resident`` -- any other tensor inside a known block, or a
       known global (``token_embd.weight``, ``output.weight``,
       ``output_hc_*.weight``).
    6. ``Other`` -- anything else, including block indices outside
       ``block_count`` and unknown global names.  ``Other`` tensors
       are still packed into ``core_resident.bin``.
    """
    layer = parse_layer(name)
    lowered = name.lower()

    if layer is None and (
        "per_layer_token_embd" in lowered or "engram" in lowered
    ):
        return TensorClass.Ple
    if "per_layer_token_embd" in lowered:
        return TensorClass.Ple

    if ".nextn." in lowered or lowered.startswith("nextn"):
        return TensorClass.Mtp
    if layer is not None and block_count is not None:
        if layer >= block_count:
            return TensorClass.Other
        if nextn_predict_layers is None:
            if layer == block_count - 1:
                return TensorClass.Mtp
        elif nextn_predict_layers > 0 and layer >= block_count - nextn_predict_layers:
            return TensorClass.Mtp

    if expert_role(name) is not None:
        return TensorClass.Expert

    if _ROPE_RE.search(name):
        return TensorClass.Rope

    if layer is not None:
        return TensorClass.Resident
    if name in _KNOWN_GLOBALS or name.startswith("output_hc_"):
        return TensorClass.Resident
    return TensorClass.Other


# --- Plan ---------------------------------------------------------------


@dataclass
class TensorPlan:
    """Planned placement of one source tensor in the bundle."""

    name: str
    tensor_class: TensorClass
    quant: str
    shape: tuple[int, ...]
    layer: int | None
    file: str
    offset: int
    bytes: int
    logical_bytes: int
    source: TensorInfo | None = None
    stacked_experts: int | None = None
    slice_bytes: int | None = None
    slice_offset_in_record: int | None = None


@dataclass
class PackPlan:
    """Full planned bundle layout, computed without copying payloads."""

    tensors: list[TensorPlan] = field(default_factory=list)
    experts: list[ExpertRecord] = field(default_factory=list)
    architecture: dict[str, Any] = field(default_factory=dict)
    block_count: int | None = None
    trunk_layers: int | None = None
    experts_per_layer: int | None = None
    ple: dict[str, Any] = field(
        default_factory=lambda: {
            "tensor": None,
            "rows": 0,
            "row_bytes": PLE_ROW_BYTES,
            "rows_per_page": PLE_ROWS_PER_PAGE,
            "pages": 0,
            "bytes": 0,
        }
    )
    files: dict[str, int] = field(default_factory=dict)

    @property
    def class_counts(self) -> dict[str, int]:
        counts = {cls.value: 0 for cls in TensorClass}
        for plan in self.tensors:
            counts[plan.tensor_class.value] += 1
        return counts

    @property
    def core_bytes(self) -> int:
        return self.files.get(CORE_RESIDENT_FILE, 0)

    @property
    def experts_bytes(self) -> int:
        return self.files.get(EXPERTS_FILE, 0)

    @property
    def expert_index_bytes(self) -> int:
        return self.files.get(EXPERT_INDEX_FILE, 0)

    @property
    def ple_bytes(self) -> int:
        return self.files.get(PLE_FILE, 0)


def _coerce_shards(shards) -> ShardSet:
    if isinstance(shards, ShardSet):
        return shards
    if isinstance(shards, (str, bytes)) or hasattr(shards, "__fspath__"):
        return read_all([shards])
    items = list(shards)
    if not items:
        raise PackError("build_plan: no shards given")
    if all(isinstance(i, (str, bytes)) or hasattr(i, "__fspath__") for i in items):
        return read_all(items)
    # GGUFMeta sequence (or a single meta): reuse the reader's coercion.
    from .gguf_reader import _coerce_shard_set

    return _coerce_shard_set(items)


def _nextn_layers(metadata: Mapping[str, Any], arch: Any) -> int | None:
    keys = []
    if isinstance(arch, str) and arch:
        keys.append(f"{arch}.nextn_predict_layers")
    keys.append("nextn_predict_layers")
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    for key in sorted(metadata):
        if key.endswith(".nextn_predict_layers"):
            value = metadata[key]
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def build_plan(shards) -> PackPlan:
    """Compute the bundle layout for a shard set without copying data.

    ``shards`` may be a :class:`ShardSet`, one path, a sequence of
    paths, or a sequence of parsed shard headers, exactly as accepted
    by the GGUF reader's coercion.  Per-class tensor counts are
    available as ``plan.class_counts`` so any unexpected ``Other``
    tensors are visible to the caller.
    """
    shard_set = _coerce_shards(shards)

    names = [t.name for t in shard_set.tensors]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise PackError(f"duplicate tensor names across shards: {duplicates}")

    summary = architecture_summary(shard_set.metadata, shard_set.tensors)
    block_count = summary.get("block_count")
    if block_count is None:
        layers = [parse_layer(t.name) for t in shard_set.tensors]
        present = [layer for layer in layers if layer is not None]
        block_count = max(present) + 1 if present else None
    nextn = _nextn_layers(shard_set.metadata, shard_set.metadata.get("general.architecture"))
    if nextn is None:
        # No metadata: a prediction block is present only if some
        # tensor name actually carries a .nextn. segment.
        nextn = 1 if any(".nextn." in t.name.lower() for t in shard_set.tensors) else 0
    if block_count is not None and 0 <= nextn <= block_count:
        trunk = block_count - nextn
    else:
        trunk = block_count

    classified: list[tuple[TensorInfo, TensorClass]] = []
    for tensor in shard_set.tensors:
        cls = classify_tensor(tensor.name, block_count, nextn)
        classified.append((tensor, cls))

    # Group trunk stacked experts by layer and role.
    by_layer_role: dict[int, dict[str, TensorInfo]] = {}
    for tensor, cls in classified:
        if cls is TensorClass.Expert:
            layer = parse_layer(tensor.name)
            role = expert_role(tensor.name)
            assert layer is not None and role is not None
            by_layer_role.setdefault(layer, {})[role] = tensor

    experts_per_layer: int | None = None
    if trunk is not None:
        for layer in range(trunk):
            roles = by_layer_role.get(layer)
            if not roles or set(roles) != {"gate", "up", "down"}:
                found = sorted(roles) if roles else []
                raise PackError(
                    f"trunk layer {layer} must have gate/up/down stacked "
                    f"expert tensors, found roles {found}"
                )
    elif by_layer_role:
        for layer, roles in sorted(by_layer_role.items()):
            if set(roles) != {"gate", "up", "down"}:
                raise PackError(
                    f"layer {layer} has incomplete stacked expert tensors: "
                    f"{sorted(roles)}"
                )

    # Validate expert stacks and slice arithmetic.
    slice_info: dict[str, tuple[int, int, int]] = {}  # name -> (count, slice_bytes, slice_off)
    layer_slices: dict[int, dict[str, int]] = {}
    for layer in sorted(by_layer_role):
        roles = by_layer_role[layer]
        counts = {}
        slices = {}
        for role, tensor in roles.items():
            if not tensor.shape:
                raise PackError(f"expert tensor {tensor.name!r} has no shape")
            count = tensor.shape[0]
            if count <= 0 or tensor.byte_size % count != 0:
                raise PackError(
                    f"expert tensor {tensor.name!r} byte size {tensor.byte_size} "
                    f"is not divisible by expert count {count}"
                )
            slice_bytes = tensor.byte_size // count
            slice_elems = tensor.n_elements // count
            if tensor.n_elements % count != 0 or slice_elems % quant_block_size(tensor.quant)[0] != 0:
                raise PackError(
                    f"expert tensor {tensor.name!r} slice is not a whole "
                    "number of quant blocks"
                )
            # Every slice's quant must be representable by the engine
            # enum; gate/up/down may legitimately differ (see module
            # docstring), but an unrepresentable quant is an error.
            engine_quant_value(tensor.quant)
            counts[role] = count
            slices[role] = slice_bytes
        if len(set(counts.values())) != 1:
            raise PackError(
                f"layer {layer} stacked expert tensors disagree on expert "
                f"count: {counts}"
            )
        count = next(iter(counts.values()))
        if experts_per_layer is None:
            experts_per_layer = count
        elif experts_per_layer != count:
            raise PackError(
                f"layer {layer} expert count {count} differs from "
                f"earlier layers ({experts_per_layer})"
            )
        layer_slices[layer] = slices
        offsets = {
            "gate": 0,
            "up": slices["gate"],
            "down": slices["gate"] + slices["up"],
        }
        for role, tensor in roles.items():
            slice_info[tensor.name] = (count, slices[role], offsets[role])

    meta_expert_count = summary.get("expert_count")
    if (
        meta_expert_count is not None
        and experts_per_layer is not None
        and meta_expert_count != experts_per_layer
    ):
        raise PackError(
            f"metadata expert_count={meta_expert_count} does not match "
            f"stacked tensor expert axis ({experts_per_layer})"
        )

    # PLE tensor (at most one).
    ple_tensors = [t for t, cls in classified if cls is TensorClass.Ple]
    if len(ple_tensors) > 1:
        raise PackError(
            f"expected at most one PLE tensor, found {[t.name for t in ple_tensors]}"
        )
    ple_info = {
        "tensor": None,
        "rows": 0,
        "row_bytes": PLE_ROW_BYTES,
        "rows_per_page": PLE_ROWS_PER_PAGE,
        "pages": 0,
        "bytes": 0,
    }
    if ple_tensors:
        ple_info = ple_geometry(ple_tensors[0])

    # Expert records, layer-major at cumulative padded offsets.
    experts: list[ExpertRecord] = []
    cursor = 0
    for layer in sorted(by_layer_role):
        roles = by_layer_role[layer]
        slices = layer_slices[layer]
        unpadded = slices["gate"] + slices["up"] + slices["down"]
        padded = align_up(unpadded)
        gate_engine = engine_quant_value(roles["gate"].quant)
        for expert_idx in range(experts_per_layer or 0):
            experts.append(
                ExpertRecord(
                    offset=cursor,
                    bytes=padded,
                    quant_type=gate_engine,
                    flags=0,
                    layer=layer,
                    expert=expert_idx,
                    reserved=0,
                    gate_quant=roles["gate"].quant,
                    up_quant=roles["up"].quant,
                    down_quant=roles["down"].quant,
                    gate_bytes=slices["gate"],
                    up_bytes=slices["up"],
                    down_bytes=slices["down"],
                    unpadded_bytes=unpadded,
                )
            )
            cursor += padded
    experts_size = cursor

    # Tensor placements.
    tensor_plans: list[TensorPlan] = []
    core_cursor = 0
    expert0_by_layer = {
        record.layer: record
        for record in experts
        if record.expert == 0
    }
    for tensor, cls in classified:
        layer = parse_layer(tensor.name)
        if cls is TensorClass.Ple:
            tensor_plans.append(
                TensorPlan(
                    name=tensor.name,
                    tensor_class=cls,
                    quant=tensor.quant,
                    shape=tensor.shape,
                    layer=layer,
                    file=PLE_FILE,
                    offset=0,
                    bytes=tensor.byte_size,
                    logical_bytes=tensor.byte_size,
                    source=tensor,
                )
            )
        elif cls is TensorClass.Expert:
            count, slice_bytes, slice_off = slice_info[tensor.name]
            assert layer is not None
            base = expert0_by_layer[layer]
            tensor_plans.append(
                TensorPlan(
                    name=tensor.name,
                    tensor_class=cls,
                    quant=tensor.quant,
                    shape=tensor.shape,
                    layer=layer,
                    file=EXPERTS_FILE,
                    offset=base.offset + slice_off,
                    bytes=slice_bytes,
                    logical_bytes=tensor.byte_size,
                    source=tensor,
                    stacked_experts=count,
                    slice_bytes=slice_bytes,
                    slice_offset_in_record=slice_off,
                )
            )
        else:
            offset = align_up(core_cursor)
            tensor_plans.append(
                TensorPlan(
                    name=tensor.name,
                    tensor_class=cls,
                    quant=tensor.quant,
                    shape=tensor.shape,
                    layer=layer,
                    file=CORE_RESIDENT_FILE,
                    offset=offset,
                    bytes=tensor.byte_size,
                    logical_bytes=tensor.byte_size,
                    source=tensor,
                )
            )
            core_cursor = offset + tensor.byte_size

    files = {
        CORE_RESIDENT_FILE: core_cursor,
        EXPERTS_FILE: experts_size,
        EXPERT_INDEX_FILE: len(experts) * RECORD_SIZE,
        PLE_FILE: ple_info["bytes"],
    }
    return PackPlan(
        tensors=tensor_plans,
        experts=experts,
        architecture=dict(summary),
        block_count=block_count,
        trunk_layers=trunk,
        experts_per_layer=experts_per_layer,
        ple=ple_info,
        files=files,
    )
