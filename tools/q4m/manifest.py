"""Manifest schema for a packed bundle (``manifest.json``).

The manifest is the contract between the offline packer and any
later reader of the bundle: a reader must be able to locate and
interpret every byte from ``manifest.json`` alone, without the
source shards.  The schema (version 1) is::

    {
      "version": 1,
      "page_size": 4096,
      "files": {
        "core_resident.bin": {"bytes": N},
        "experts_4k.bin": {"bytes": N},
        "expert_index.bin": {"bytes": N},
        "engram_ple.bin": {"bytes": N}
      },
      "expert_record": {
        "size": 24,
        "format": "<QIHHHHI",
        "fields": [
          {"name": "offset",     "type": "u64", "offset": 0,  "bytes": 8},
          {"name": "bytes",      "type": "u32", "offset": 8,  "bytes": 4},
          {"name": "quant_type", "type": "u16", "offset": 12, "bytes": 2},
          {"name": "flags",      "type": "u16", "offset": 14, "bytes": 2},
          {"name": "layer",      "type": "u16", "offset": 16, "bytes": 2},
          {"name": "expert",     "type": "u16", "offset": 18, "bytes": 2},
          {"name": "reserved",   "type": "u32", "offset": 20, "bytes": 4}
        ],
        "quant_type": "engine enum value of the gate slice quant; see below",
        "quant_by_name": {"IQ2_XXS": 1, "...": 0}
      },
      "tensors": [
        {"name": str, "class": "Resident|Mtp|Expert|Ple|Rope|Other",
         "quant": GGUF quant name, "shape": [outermost-first dims],
         "file": basename, "offset": int, "bytes": int,
         "layer": int or null}
      ],
      "experts": [
        {"layer": int, "expert": int, "global_id": int, "offset": int,
         "bytes": int (padded), "quant": gate quant name, "flags": int,
         "gate_quant": str, "up_quant": str, "down_quant": str,
         "gate_bytes": int, "up_bytes": int, "down_bytes": int,
         "unpadded_bytes": int}
      ],
      "ple": {"tensor": str or null, "rows": int, "row_bytes": 72,
              "rows_per_page": 56, "pages": int, "bytes": int},
      "totals": {
        "bytes_by_class": {class name: logical payload bytes},
        "bytes_by_file": {basename: exact file size},
        "tensor_count": int
      },
      "architecture": {
        "block_count": int or null, "expert_count": int or null,
        "active_experts": int or null, "q_heads": int or null,
        "kv_heads": int or null, "head_dim": int or null,
        "qsa_layers": int or null, "deltanet_layers": int or null,
        "vocab_size": int or null, "split_count": int or null
      }
    }

Field meanings and invariants a reader may rely on:

* ``files[name].bytes`` is the exact size of that bundle file.
* ``tensors`` has one entry per source tensor.  For whole tensors,
  ``offset``/``bytes`` span the payload inside ``file`` at a 4 KiB
  aligned offset.  For stacked trunk-expert tensors the entry points
  at expert 0's slice (``bytes`` is that one slice) and additionally
  carries ``stacked_experts``, ``slice_bytes`` and
  ``slice_offset_in_record``; expert ``e``'s slice of that tensor is
  at ``experts[e].offset + slice_offset_in_record`` in
  ``experts_4k.bin``.  See the layout module docstring for why.
* ``experts`` is sorted layer-major (``global_id = layer *
  experts_per_layer + expert``, ascending ``offset``).  Each record
  in ``experts_4k.bin`` is gate slice, then up slice, then down
  slice, then zero padding to a 4096 multiple; ``bytes`` is the
  padded length and ``unpadded_bytes`` the payload length.
* ``quant`` in an expert entry (and ``quant_type`` in the binary
  ``expert_index.bin`` record, as an engine enum value) is the
  *gate* slice's quant.  Gate, up and down quants may differ within
  an expert and across layers, so readers must use ``up_quant`` /
  ``down_quant`` and the per-slice byte counts for those slices.
* ``totals.bytes_by_class`` sums logical (unpadded) source payload
  bytes per class; for a stacked expert tensor that is
  ``slice_bytes * stacked_experts``, not the entry's ``bytes``.
* ``ple`` describes ``engram_ple.bin``: row ``r`` of the source
  table sits at page ``r // rows_per_page`` (4096 bytes per page)
  plus ``(r % rows_per_page) * row_bytes``.

``expert_index.bin`` records decode (little-endian, see
``expert_record.format``) to exactly the ``experts`` list:
offset, padded bytes, gate quant engine value, flags, layer,
expert, reserved 0.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .layout import (
    BUNDLE_FILES,
    ENGINE_QUANT_BY_NAME,
    RECORD_FIELDS,
    RECORD_FORMAT,
    RECORD_SIZE,
    PAGE_SIZE,
    PackError,
    PackPlan,
    TensorClass,
)

__all__ = [
    "BundleManifest",
    "MANIFEST_VERSION",
    "MANIFEST_FILENAME",
    "manifest_from_plan",
    "write_manifest",
    "read_manifest",
]

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "manifest.json"

_ARCHITECTURE_KEYS = (
    "block_count",
    "expert_count",
    "active_experts",
    "q_heads",
    "kv_heads",
    "head_dim",
    "qsa_layers",
    "deltanet_layers",
    "vocab_size",
    "split_count",
)


@dataclass
class BundleManifest:
    """In-memory form of ``manifest.json`` (schema version 1)."""

    files: dict[str, Any] = field(default_factory=dict)
    expert_record: dict[str, Any] = field(default_factory=dict)
    tensors: list[dict[str, Any]] = field(default_factory=list)
    experts: list[dict[str, Any]] = field(default_factory=list)
    ple: dict[str, Any] = field(default_factory=dict)
    totals: dict[str, Any] = field(default_factory=dict)
    architecture: dict[str, Any] = field(default_factory=dict)
    version: int = MANIFEST_VERSION
    page_size: int = PAGE_SIZE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "page_size": self.page_size,
            "files": copy.deepcopy(self.files),
            "expert_record": copy.deepcopy(self.expert_record),
            "tensors": copy.deepcopy(self.tensors),
            "experts": copy.deepcopy(self.experts),
            "ple": copy.deepcopy(self.ple),
            "totals": copy.deepcopy(self.totals),
            "architecture": copy.deepcopy(self.architecture),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BundleManifest":
        if not isinstance(data, dict):
            raise PackError("manifest must be a JSON object")
        version = data.get("version")
        if version != MANIFEST_VERSION:
            raise PackError(
                f"unsupported manifest version {version!r}, "
                f"expected {MANIFEST_VERSION}"
            )
        page_size = data.get("page_size")
        if page_size != PAGE_SIZE:
            raise PackError(
                f"unsupported manifest page_size {page_size!r}, expected {PAGE_SIZE}"
            )
        for key in ("files", "expert_record", "tensors", "experts", "ple", "totals", "architecture"):
            if key not in data:
                raise PackError(f"manifest is missing required key {key!r}")
        return cls(
            files=data["files"],
            expert_record=data["expert_record"],
            tensors=data["tensors"],
            experts=data["experts"],
            ple=data["ple"],
            totals=data["totals"],
            architecture=data["architecture"],
            version=version,
            page_size=page_size,
        )


def manifest_from_plan(plan: PackPlan) -> BundleManifest:
    """Build the manifest dict describing a planned bundle."""
    files = {name: {"bytes": int(plan.files.get(name, 0))} for name in BUNDLE_FILES}

    expert_record = {
        "size": RECORD_SIZE,
        "format": RECORD_FORMAT,
        "fields": copy.deepcopy(RECORD_FIELDS),
        "quant_type": "engine enum value of the gate slice quant",
        "quant_by_name": dict(ENGINE_QUANT_BY_NAME),
    }

    tensors: list[dict[str, Any]] = []
    bytes_by_class = {cls.value: 0 for cls in TensorClass}
    for entry in plan.tensors:
        item: dict[str, Any] = {
            "name": entry.name,
            "class": entry.tensor_class.value,
            "quant": entry.quant,
            "shape": list(entry.shape),
            "file": entry.file,
            "offset": int(entry.offset),
            "bytes": int(entry.bytes),
            "layer": entry.layer,
        }
        if entry.stacked_experts is not None:
            item["stacked_experts"] = int(entry.stacked_experts)
            item["slice_bytes"] = int(entry.slice_bytes or 0)
            item["slice_offset_in_record"] = int(entry.slice_offset_in_record or 0)
        tensors.append(item)
        bytes_by_class[entry.tensor_class.value] += int(entry.logical_bytes)

    experts_per_layer = plan.experts_per_layer or 0
    experts: list[dict[str, Any]] = []
    for record in plan.experts:
        experts.append(
            {
                "layer": int(record.layer),
                "expert": int(record.expert),
                "global_id": int(record.layer * experts_per_layer + record.expert),
                "offset": int(record.offset),
                "bytes": int(record.bytes),
                "quant": record.gate_quant,
                "flags": int(record.flags),
                "gate_quant": record.gate_quant,
                "up_quant": record.up_quant,
                "down_quant": record.down_quant,
                "gate_bytes": int(record.gate_bytes),
                "up_bytes": int(record.up_bytes),
                "down_bytes": int(record.down_bytes),
                "unpadded_bytes": int(record.unpadded_bytes),
            }
        )

    ple = {
        "tensor": plan.ple.get("tensor"),
        "rows": int(plan.ple.get("rows", 0)),
        "row_bytes": int(plan.ple.get("row_bytes", 72)),
        "rows_per_page": int(plan.ple.get("rows_per_page", 56)),
        "pages": int(plan.ple.get("pages", 0)),
        "bytes": int(plan.ple.get("bytes", 0)),
    }

    totals = {
        "bytes_by_class": bytes_by_class,
        "bytes_by_file": {name: int(plan.files.get(name, 0)) for name in BUNDLE_FILES},
        "tensor_count": len(plan.tensors),
    }

    architecture = {key: plan.architecture.get(key) for key in _ARCHITECTURE_KEYS}

    return BundleManifest(
        files=files,
        expert_record=expert_record,
        tensors=tensors,
        experts=experts,
        ple=ple,
        totals=totals,
        architecture=architecture,
    )


def _manifest_path(dest) -> Path:
    path = Path(os.fspath(dest))
    if path.suffix == ".json":
        return path
    return path / MANIFEST_FILENAME


def write_manifest(manifest: BundleManifest, dest) -> Path:
    """Write ``manifest`` as JSON.  ``dest`` is a bundle dir or a .json path."""
    if not isinstance(manifest, BundleManifest):
        raise PackError(f"write_manifest expects a BundleManifest, got {type(manifest).__name__}")
    path = _manifest_path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.to_dict(), indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def read_manifest(bundle_dir) -> BundleManifest:
    """Read and validate the top-level structure of a bundle manifest.

    ``bundle_dir`` may be the bundle directory or the path of the
    manifest JSON file itself.
    """
    path = Path(os.fspath(bundle_dir))
    if path.is_dir() or path.suffix != ".json":
        path = path / MANIFEST_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PackError(f"cannot read manifest {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PackError(f"manifest {path} is not valid JSON: {exc}") from exc
    return BundleManifest.from_dict(data)
