"""Fast, zero-dependency GGUF v2/v3 header & tensor metadata scanner."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF value type IDs
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9

# (block_size, type_size_bytes) for GGML tensor types (from ggml.h / ggml.c)
_GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (128, 34),  # Q2_0
    43: (1, 1),     # F8_E4M3
}

# Only keep metadata keys we care about so parsing stays tiny and fast.
_INTERESTING_SUFFIXES = (
    "general.architecture",
    "general.name",
    "general.size_label",
    "general.file_type",
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".embedding_length_per_layer",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".full_attention_interval",
    ".ssm.conv_kernel",
    ".nextn_predict_layers",
    ".mtp_num_hidden_layers",
    ".expert_count",
    ".expert_used_count",
)

_QUANT_RE = re.compile(
    r"[-_.]("
    r"IQ[1-4]_(?:XXS|XS|S|M|NL)"
    r"|Q[2-8]_(?:K_(?:XXS|XS|S|M|L|XL|P)|K|0|1)"
    r"|BF16|F16|F32|FP16|FP8|MXFP4|TQ[12]_0"
    r")(?:[-_.]|$)",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


@dataclass
class ModelInfo:
    model_id: str
    path: Path
    size_bytes: int
    shard_count: int = 1
    mmproj_path: Path | None = None
    mtp_draft_path: Path | None = None
    architecture: str = "unknown"
    name: str = ""
    quantization: str = "unknown"
    size_label: str = ""
    block_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    head_count: int = 0
    head_count_kv: int = 0
    kv_layer_count: int = 0
    key_length: int = 0
    value_length: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    is_hybrid_attention: bool = False
    has_ple: bool = False
    lazy_tensor_bytes: int = 0
    has_mtp: bool = False
    mtp_source: str = ""
    parse_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)

    @property
    def size_mib(self) -> float:
        return self.size_bytes / (1024**2)

    @property
    def lazy_size_gib(self) -> float:
        return self.lazy_tensor_bytes / (1024**3)

    @property
    def vram_weights_mib(self) -> float:
        """Resident weight size in MiB after excluding lazy SSD/RAM tensors (e.g. PLE/Engram)."""
        resident = max(0, self.size_bytes - self.lazy_tensor_bytes)
        return resident / (1024**2)

    @property
    def vram_weights_gib(self) -> float:
        return self.vram_weights_mib / 1024.0

    @property
    def effective_head_dim_k(self) -> int:
        if self.key_length > 0:
            return self.key_length
        if self.embedding_length > 0 and self.head_count > 0:
            return self.embedding_length // self.head_count
        return 128

    @property
    def effective_head_dim_v(self) -> int:
        if self.value_length > 0:
            return self.value_length
        return self.effective_head_dim_k


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF while reading GGUF (expected {n} bytes, got {len(data)})")
    return data


def _read_u64(fh: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8))[0]


def _read_u32(fh: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fh, 4))[0]


def _read_string(fh: BinaryIO) -> str:
    length = _read_u64(fh)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_string(fh: BinaryIO) -> None:
    length = _read_u64(fh)
    fh.seek(length, 1)


def _skip_value(fh: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_FORMATS:
        fh.seek(_SCALAR_FORMATS[vtype][1], 1)
    elif vtype == _TYPE_STRING:
        _skip_string(fh)
    elif vtype == _TYPE_ARRAY:
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if elem_type in _SCALAR_FORMATS:
            fh.seek(count * _SCALAR_FORMATS[elem_type][1], 1)
        elif elem_type == _TYPE_STRING:
            for _ in range(count):
                _skip_string(fh)
        else:
            for _ in range(count):
                _skip_value(fh, elem_type)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_value(fh: BinaryIO, vtype: int, max_array: int = 256) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == _TYPE_STRING:
        return _read_string(fh)
    if vtype == _TYPE_ARRAY:
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if count > max_array:
            # Skip oversized arrays (e.g. tokenizer vocab)
            if elem_type in _SCALAR_FORMATS:
                fh.seek(count * _SCALAR_FORMATS[elem_type][1], 1)
            elif elem_type == _TYPE_STRING:
                for _ in range(count):
                    _skip_string(fh)
            else:
                for _ in range(count):
                    _skip_value(fh, elem_type)
            return None
        return [_read_value(fh, elem_type, max_array=max_array) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _is_interesting_key(key: str) -> bool:
    if key in ("general.architecture", "general.name", "general.size_label", "general.file_type"):
        return True
    if "mtp" in key.lower() or "nextn" in key.lower():
        return True
    return key.endswith(_INTERESTING_SUFFIXES)


def _guess_quant_from_filename(name: str) -> str:
    m = _QUANT_RE.search(name)
    if m:
        return m.group(1).upper()
    return "unknown"


def _tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    if not dims:
        return 0
    block_size, type_size = _GGML_TYPE_INFO.get(ggml_type, (1, 1))
    ne0 = dims[0]
    row_bytes = ((ne0 + block_size - 1) // block_size) * type_size
    other = 1
    for d in dims[1:]:
        other *= d
    return row_bytes * other


def _scan_shard_tensors(
    path: Path,
    info: ModelInfo,
    mtp_block_prefix: str | None,
) -> None:
    """Scan only the tensor header table of a shard to accumulate lazy PLE sizes and MTP tensors."""
    with open(path, "rb") as fh:
        if _read_exact(fh, 4) != GGUF_MAGIC:
            return
        version = _read_u32(fh)
        if version not in (2, 3):
            return
        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)
        for _ in range(kv_count):
            _skip_string(fh)
            vtype = _read_u32(fh)
            _skip_value(fh, vtype)
        for _ in range(tensor_count):
            tname = _read_string(fh)
            n_dims = _read_u32(fh)
            dims = [_read_u64(fh) for _ in range(n_dims)]
            ggml_type = _read_u32(fh)
            fh.seek(8, 1)  # offset
            tl = tname.lower()
            if "per_layer_token_embd" in tl and tl.endswith(".weight"):
                info.has_ple = True
                info.lazy_tensor_bytes += _tensor_nbytes(dims, ggml_type)
            if not info.has_mtp:
                if "mtp" in tl or "nextn" in tl:
                    info.has_mtp = True
                    info.mtp_source = f"tensor:{tname}"
                elif mtp_block_prefix and tname.startswith(mtp_block_prefix):
                    info.has_mtp = True
                    info.mtp_source = f"tensor:{tname}"


def inspect_gguf(
    path: Path,
    total_size_bytes: int | None = None,
    shard_count: int = 1,
    mmproj_path: Path | None = None,
    mtp_draft_path: Path | None = None,
    extra_shards: list[Path] | None = None,
) -> ModelInfo:
    """Read GGUF header metadata and tensor names without loading weights."""
    size_bytes = total_size_bytes if total_size_bytes is not None else path.stat().st_size
    model_id = path.stem
    shard_match = _SHARD_RE.match(path.name)
    if shard_match:
        model_id = shard_match.group("base")

    info = ModelInfo(
        model_id=model_id,
        path=path,
        size_bytes=size_bytes,
        shard_count=shard_count,
        mmproj_path=mmproj_path,
        mtp_draft_path=mtp_draft_path,
        quantization=_guess_quant_from_filename(path.name),
    )
    if mtp_draft_path is not None:
        info.has_mtp = True
        info.mtp_source = f"sidecar:{mtp_draft_path.name}"

    try:
        with open(path, "rb") as fh:
            magic = _read_exact(fh, 4)
            if magic != GGUF_MAGIC:
                info.parse_error = f"Not a GGUF file (magic={magic!r})"
                return info

            version = _read_u32(fh)
            if version not in (2, 3):
                info.parse_error = f"Unsupported GGUF version: {version}"
                return info

            tensor_count = _read_u64(fh)
            kv_count = _read_u64(fh)

            meta: dict[str, Any] = {}
            for _ in range(kv_count):
                key = _read_string(fh)
                vtype = _read_u32(fh)
                if _is_interesting_key(key):
                    val = _read_value(fh, vtype)
                    if val is not None:
                        meta[key] = val
                else:
                    _skip_value(fh, vtype)

            arch = str(meta.get("general.architecture", "unknown"))
            info.architecture = arch
            info.name = str(meta.get("general.name", ""))
            info.size_label = str(meta.get("general.size_label", ""))

            def _get_arch(suffix: str, default: Any = 0) -> Any:
                return meta.get(f"{arch}.{suffix}", default)

            info.block_count = int(_get_arch("block_count", 0) or 0)
            info.context_length = int(_get_arch("context_length", 0) or 0)
            info.embedding_length = int(_get_arch("embedding_length", 0) or 0)

            head_count_raw = _get_arch("attention.head_count", 0)
            if isinstance(head_count_raw, list):
                nonzero = [int(x) for x in head_count_raw if x]
                info.head_count = max(nonzero) if nonzero else 0
            else:
                info.head_count = int(head_count_raw or 0)

            kv_raw = _get_arch("attention.head_count_kv", 0)
            if isinstance(kv_raw, list):
                nonzero_kv = [int(x) for x in kv_raw if x]
                info.kv_layer_count = len(nonzero_kv)
                info.head_count_kv = max(nonzero_kv) if nonzero_kv else 0
                if info.block_count > 0 and 0 < info.kv_layer_count < info.block_count:
                    info.is_hybrid_attention = True
            else:
                info.head_count_kv = int(kv_raw or 0)
                full_attn_interval = int(_get_arch("full_attention_interval", 0) or 0)
                if full_attn_interval > 1 and info.block_count > 0:
                    info.kv_layer_count = max(1, info.block_count // full_attn_interval)
                    info.is_hybrid_attention = True
                else:
                    info.kv_layer_count = info.block_count

            info.key_length = int(_get_arch("attention.key_length", 0) or 0)
            info.value_length = int(_get_arch("attention.value_length", 0) or 0)
            info.expert_count = int(_get_arch("expert_count", 0) or 0)
            info.expert_used_count = int(_get_arch("expert_used_count", 0) or 0)
            if _get_arch("ssm.conv_kernel", 0):
                info.is_hybrid_attention = True
            if _get_arch("embedding_length_per_layer", 0):
                info.has_ple = True

            # Check metadata-level MTP indicators
            for k, v in meta.items():
                kl = k.lower()
                if ("nextn_predict_layers" in kl or "mtp_num_hidden_layers" in kl) and isinstance(v, int) and v > 0:
                    info.has_mtp = True
                    info.mtp_source = f"metadata:{k}={v}"
                    break

            # Scan tensor headers for embedded MTP heads and lazy PLE/Engram tables
            mtp_block_prefix = f"blk.{info.block_count}." if info.block_count > 0 else None
            for _ in range(tensor_count):
                tname = _read_string(fh)
                n_dims = _read_u32(fh)
                dims = [_read_u64(fh) for _ in range(n_dims)]
                ggml_type = _read_u32(fh)
                fh.seek(8, 1)  # offset
                tl = tname.lower()
                if "per_layer_token_embd" in tl and tl.endswith(".weight"):
                    info.has_ple = True
                    info.lazy_tensor_bytes += _tensor_nbytes(dims, ggml_type)
                if not info.has_mtp:
                    if "mtp" in tl or "nextn" in tl:
                        info.has_mtp = True
                        info.mtp_source = f"tensor:{tname}"
                    elif mtp_block_prefix and tname.startswith(mtp_block_prefix):
                        info.has_mtp = True
                        info.mtp_source = f"tensor:{tname}"

            info.extra = meta
        # Scan additional shards (if multi-shard GGUF) so PLE/MTP tensors in later shards are detected
        if extra_shards:
            mtp_block_prefix = f"blk.{info.block_count}." if info.block_count > 0 else None
            for shard_path in extra_shards:
                _scan_shard_tensors(shard_path, info, mtp_block_prefix)
    except Exception as exc:
        info.parse_error = str(exc)

    return info


def _match_root_mmproj(model_name: str, root_mmprojs: list[Path]) -> Path | None:
    """Match a root-level mmproj-<family>-*.gguf file to models sharing that family prefix."""
    ml = model_name.lower()
    best: tuple[int, Path] | None = None
    for mp in root_mmprojs:
        stem = mp.stem.lower()
        for prefix in ("mmproj-", "mmproj_"):
            if stem.startswith(prefix):
                stem = stem[len(prefix):]
                break
        # Strip trailing precision suffix like -bf16, -f16, -f32, -q8_0
        family = re.sub(r"[-_](?:bf16|f16|f32|fp16|q8_0)$", "", stem)
        if len(family) >= 4 and ml.startswith(family):
            if best is None or len(family) > best[0]:
                best = (len(family), mp)
    return best[1] if best is not None else None


def discover_models(models_dir: Path) -> list[ModelInfo]:
    """Discover all GGUF models in models_dir (top-level and 1-level subdirs)."""
    if not models_dir.exists():
        return []

    candidates: list[Path] = []
    for entry in sorted(models_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".gguf":
            candidates.append(entry)
        elif entry.is_dir():
            for sub in sorted(entry.iterdir()):
                if sub.is_file() and sub.suffix.lower() == ".gguf":
                    candidates.append(sub)

    # Group mmproj and mtp sidecar files by directory (and track root-level mmproj files)
    mmproj_by_dir: dict[Path, Path] = {}
    root_mmprojs: list[Path] = []
    mtp_by_dir: dict[Path, Path] = {}
    llm_files: list[Path] = []
    for f in candidates:
        low = f.name.lower()
        if low.startswith("mmproj"):
            if f.parent == models_dir:
                root_mmprojs.append(f)
            else:
                mmproj_by_dir.setdefault(f.parent, f)
        elif low.startswith("mtp-") or low.startswith("mtp_"):
            mtp_by_dir.setdefault(f.parent, f)
        else:
            llm_files.append(f)

    # Handle multi-shard GGUF models cleanly
    shard_groups: dict[tuple[Path, str], list[tuple[int, Path]]] = {}
    standalone: list[Path] = []
    for f in llm_files:
        m = _SHARD_RE.match(f.name)
        if m:
            key = (f.parent, m.group("base"))
            shard_groups.setdefault(key, []).append((int(m.group("idx")), f))
        else:
            standalone.append(f)

    models: list[ModelInfo] = []
    for f in standalone:
        mmproj = (
            mmproj_by_dir.get(f.parent)
            if f.parent != models_dir
            else _match_root_mmproj(f.stem, root_mmprojs)
        )
        mtp_sidecar = mtp_by_dir.get(f.parent) if f.parent != models_dir else None
        models.append(inspect_gguf(f, mmproj_path=mmproj, mtp_draft_path=mtp_sidecar))

    for (parent, base), items in sorted(shard_groups.items()):
        items.sort(key=lambda x: x[0])
        first_path = items[0][1]
        other_paths = [p for _, p in items[1:]]
        total_size = sum(p.stat().st_size for _, p in items)
        mmproj = (
            mmproj_by_dir.get(parent)
            if parent != models_dir
            else _match_root_mmproj(base, root_mmprojs)
        )
        mtp_sidecar = mtp_by_dir.get(parent) if parent != models_dir else None
        models.append(
            inspect_gguf(
                first_path,
                total_size_bytes=total_size,
                shard_count=len(items),
                mmproj_path=mmproj,
                mtp_draft_path=mtp_sidecar,
                extra_shards=other_paths,
            )
        )

    models.sort(key=lambda m: m.model_id.lower())
    return models


def resolve_model(query: str, models: list[ModelInfo]) -> ModelInfo | None:
    """Resolve a model by exact ID, filename, path, index, or unique substring."""
    # Direct path
    qpath = Path(query).expanduser()
    if qpath.is_file() and qpath.suffix.lower() == ".gguf":
        return inspect_gguf(qpath)

    ql = query.lower()
    # Exact match on model_id or filename
    for m in models:
        if m.model_id.lower() == ql or m.path.name.lower() == ql:
            return m

    # Case-insensitive substring match (e.g. "q4", "q5", "q8")
    matches = [m for m in models if ql in m.model_id.lower() or ql in m.path.name.lower()]
    if len(matches) == 1:
        return matches[0]
    return None
