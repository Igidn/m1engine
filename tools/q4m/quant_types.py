"""Quantization type identifiers and block sizes for GGUF tensors.

A quant type is identified by a small integer id stored in each tensor
table entry.  Quantized data is stored in fixed-size blocks: every block
holds ``block_elems`` elements in ``block_bytes`` bytes, and a tensor's
element count must be a multiple of ``block_elems``.
"""

from __future__ import annotations

__all__ = [
    "GGUFError",
    "QUANT_TYPES",
    "QUANT_IDS",
    "QUANT_BLOCK_SIZES",
    "QUANT_BLOCK_SIZES_BY_ID",
    "QUANT_INFO",
    "quant_name",
    "quant_id",
    "quant_block_size",
]


class GGUFError(ValueError):
    """Raised when a GGUF file or a quant lookup is invalid."""


# (name, id, block_elems, block_bytes)
_TABLE = (
    ("F32", 0, 1, 4),
    ("F16", 1, 1, 2),
    ("Q4_0", 2, 32, 18),
    ("Q4_1", 3, 32, 20),
    ("Q5_0", 6, 32, 22),
    ("Q5_1", 7, 32, 24),
    ("Q8_0", 8, 32, 34),
    ("Q8_1", 9, 32, 36),
    ("Q2_K", 10, 256, 84),
    ("Q3_K", 11, 256, 110),
    ("Q4_K", 12, 256, 144),
    ("Q5_K", 13, 256, 176),
    ("Q6_K", 14, 256, 210),
    ("Q8_K", 15, 256, 292),
    ("IQ2_XXS", 16, 256, 66),
    ("IQ2_XS", 17, 256, 74),
    ("IQ3_XXS", 18, 256, 98),
    ("IQ1_S", 19, 256, 50),
    ("IQ4_NL", 20, 32, 18),
    ("IQ3_S", 21, 256, 110),
    ("IQ2_S", 22, 256, 82),
    ("IQ4_XS", 23, 256, 136),
    ("I8", 24, 1, 1),
    ("I16", 25, 1, 2),
    ("I32", 26, 1, 4),
    ("I64", 27, 1, 8),
    ("F64", 28, 1, 8),
    ("IQ1_M", 29, 256, 56),
    ("BF16", 30, 1, 2),
    ("TQ1_0", 34, 256, 54),
    ("TQ2_0", 35, 256, 66),
    ("MXFP4", 39, 32, 17),
    ("NVFP4", 40, 64, 36),
    ("Q1_0", 41, 128, 18),
    ("Q2_0", 42, 64, 18),
    ("F8_E4M3", 43, 1, 1),
)

QUANT_TYPES = {name: qid for name, qid, _elems, _bytes in _TABLE}
QUANT_IDS = dict(QUANT_TYPES)
QUANT_BLOCK_SIZES = {name: (elems, nbytes) for name, _qid, elems, nbytes in _TABLE}
QUANT_BLOCK_SIZES_BY_ID = {qid: (elems, nbytes) for _name, qid, elems, nbytes in _TABLE}
QUANT_INFO = {qid: (name, elems, nbytes) for name, qid, elems, nbytes in _TABLE}

_NAME_BY_ID = {qid: name for name, qid, _elems, _bytes in _TABLE}


def quant_name(quant_id: int) -> str:
    """Return the quant type name for ``quant_id``.

    Raises GGUFError for an unknown id.
    """
    if isinstance(quant_id, bool) or not isinstance(quant_id, int):
        raise GGUFError(f"quant id must be an int, got {type(quant_id).__name__}: {quant_id!r}")
    try:
        return _NAME_BY_ID[quant_id]
    except KeyError:
        raise GGUFError(f"unknown quant type id: {quant_id}") from None


def quant_id(name: str) -> int:
    """Return the quant type id for ``name``. Raises GGUFError if unknown."""
    if not isinstance(name, str):
        raise GGUFError(f"quant name must be a str, got {type(name).__name__}: {name!r}")
    try:
        return QUANT_TYPES[name]
    except KeyError:
        raise GGUFError(f"unknown quant type name: {name!r}") from None


def quant_block_size(name_or_id: str | int) -> tuple[int, int]:
    """Return ``(block_elems, block_bytes)`` for a quant type.

    ``name_or_id`` may be either a quant name (``"Q8_0"``) or a quant
    id (``8``); both forms are accepted.  Raises GGUFError for an
    unknown name or id.
    """
    if isinstance(name_or_id, bool):
        raise GGUFError(f"unknown quant type: {name_or_id!r}")
    if isinstance(name_or_id, str):
        try:
            return QUANT_BLOCK_SIZES[name_or_id]
        except KeyError:
            raise GGUFError(f"unknown quant type name: {name_or_id!r}") from None
    if isinstance(name_or_id, int):
        try:
            return QUANT_BLOCK_SIZES_BY_ID[name_or_id]
        except KeyError:
            raise GGUFError(f"unknown quant type id: {name_or_id}") from None
    raise GGUFError(
        f"quant type must be a str name or int id, got {type(name_or_id).__name__}: {name_or_id!r}"
    )
