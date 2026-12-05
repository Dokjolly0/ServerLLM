"""Live NVIDIA GPU telemetry and dynamic VRAM/context planner."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal

from llmctl.gguf import ModelInfo

FitStatus = Literal["full_vram", "tight_vram", "hybrid"]

_KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 1.0625,
    "q5_1": 0.75,
    "q5_0": 0.6875,
    "q4_1": 0.625,
    "q4_0": 0.5625,
    "iq4_nl": 0.5625,
}

_CTX_LADDER = [131072, 98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 4096]


@dataclass
class GpuProcess:
    pid: int
    name: str
    used_mib: int


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    temperature_c: int
    power_draw_w: float
    power_limit_w: float
    utilization_pct: int
    persistence_mode: bool
    processes: list[GpuProcess]

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024.0

    @property
    def used_gib(self) -> float:
        return self.used_mib / 1024.0

    @property
    def free_gib(self) -> float:
        return self.free_mib / 1024.0


@dataclass
class RuntimePlan:
    model: ModelInfo
    fit: FitStatus
    ngl: str  # "all" or "auto" (with --fit on)
    ctx_size: int
    kv_type: str
    use_mtp: bool
    cpu_threads: int | None
    est_weights_mib: int
    est_kv_mib: int
    est_total_vram_mib: int
    available_vram_mib: int
    notes: list[str]


def _safe_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val.strip()))
    except ValueError:
        return default


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except ValueError:
        return default


def query_gpu() -> GpuInfo | None:
    """Query primary NVIDIA GPU stats using nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,"
                "temperature.gpu,power.draw,power.limit,utilization.gpu,persistence_mode",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None

    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        return None

    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 10:
        return None

    processes: list[GpuProcess] = []
    try:
        pres = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for pln in pres.stdout.splitlines():
            pp = [x.strip() for x in pln.split(",")]
            if len(pp) >= 3:
                processes.append(GpuProcess(pid=_safe_int(pp[0]), name=pp[1], used_mib=_safe_int(pp[2])))
    except (subprocess.SubprocessError, OSError):
        pass

    return GpuInfo(
        index=_safe_int(parts[0]),
        name=parts[1],
        total_mib=_safe_int(parts[2]),
        used_mib=_safe_int(parts[3]),
        free_mib=_safe_int(parts[4]),
        temperature_c=_safe_int(parts[5]),
        power_draw_w=_safe_float(parts[6]),
        power_limit_w=_safe_float(parts[7]),
        utilization_pct=_safe_int(parts[8]),
        persistence_mode=parts[9].lower() in ("enabled", "on", "1"),
        processes=processes,
    )


def estimate_kv_mib_per_1k_tokens(model: ModelInfo, kv_type: str = "q8_0") -> float:
    """Estimate KV cache MiB per 1024 tokens from GGUF architecture metadata."""
    bpe = _KV_BYTES_PER_ELEMENT.get(kv_type.lower(), 1.0625)
    layers = model.kv_layer_count or model.block_count
    kv_heads = model.head_count_kv
    if layers > 0 and kv_heads > 0:
        # K + V per token across active KV layers
        bytes_per_token = layers * kv_heads * (model.effective_head_dim_k + model.effective_head_dim_v) * bpe
        return (bytes_per_token * 1024.0) / (1024.0 * 1024.0)

    # Conservative fallback for ~27B-32B dense models when GGUF headers are unavailable
    return 96.0 * (bpe / 1.0625)


def plan_model_runtime(
    model: ModelInfo,
    gpu: GpuInfo | None,
    *,
    kv_type: str = "q8_0",
    ctx_override: int | None = None,
    enable_mtp: bool = True,
    safety_margin_mib: int = 1024,
    cpu_threads: int = 16,
    use_total_vram_budget: bool = False,
) -> RuntimePlan:
    """Calculate optimal llama-server runtime parameters for a model on the detected GPU.

    If `use_total_vram_budget=True` (e.g. for static presets.ini generation), assumes
    typical desktop overhead (~1.2 GiB) rather than momentary free VRAM if another model
    is currently loaded.
    """
    notes: list[str] = []

    if gpu is not None:
        if use_total_vram_budget:
            # Reserve realistic desktop/KDE + safety headroom (~2.4 GiB) for static presets.ini
            budget_mib = max(0, gpu.total_mib - max(2400, safety_margin_mib + 1400))
        else:
            budget_mib = max(0, gpu.free_mib - safety_margin_mib)
    else:
        # Fallback to RTX 4090 24 GiB estimate if nvidia-smi is absent
        budget_mib = 24564 - 2400

    weights_mib = int(round(model.size_mib))
    if model.mmproj_path is not None and model.mmproj_path.exists():
        weights_mib += int(round(model.mmproj_path.stat().st_size / (1024**2)))

    use_mtp = bool(enable_mtp and model.has_mtp)
    # Compute graph / CUDA workspace / cuBLAS scratchpad overhead
    compute_overhead_mib = 550 + (300 if use_mtp else 0)

    kv_per_1k = estimate_kv_mib_per_1k_tokens(model, kv_type=kv_type)
    model_max_ctx = model.context_length if model.context_length > 0 else 131072
    remaining_for_kv = budget_mib - weights_mib - compute_overhead_mib

    # Minimum viable KV for full-VRAM operation (8192 tokens)
    min_full_vram_kv = int(round((8192 / 1024.0) * kv_per_1k))

    if remaining_for_kv < min_full_vram_kv:
        # Model exceeds free VRAM -> Hybrid GPU+CPU offload with llama.cpp --fit on
        chosen_ctx = ctx_override if ctx_override else min(16384, model_max_ctx)
        est_kv = int(round((chosen_ctx / 1024.0) * kv_per_1k))
        notes.append(
            f"Supera la VRAM libera ({budget_mib / 1024:.1f} GiB utili): uso offload ibrido GPU+CPU (--fit on, {cpu_threads} core fisici)."
        )
        if use_mtp:
            notes.append("MTP disabilitato in modalità ibrida per evitare overhead sul bus PCIe.")
            use_mtp = False
        return RuntimePlan(
            model=model,
            fit="hybrid",
            ngl="auto",
            ctx_size=chosen_ctx,
            kv_type=kv_type,
            use_mtp=use_mtp,
            cpu_threads=cpu_threads,
            est_weights_mib=weights_mib,
            est_kv_mib=est_kv,
            est_total_vram_mib=weights_mib + compute_overhead_mib + est_kv,
            available_vram_mib=budget_mib,
            notes=notes,
        )

    # Full VRAM fits! Pick the largest comfortable context window.
    if ctx_override is not None:
        chosen_ctx = min(ctx_override, model_max_ctx)
    else:
        chosen_ctx = 8192
        for candidate in _CTX_LADDER:
            if candidate > model_max_ctx:
                continue
            needed_kv = (candidate / 1024.0) * kv_per_1k
            if needed_kv <= remaining_for_kv:
                chosen_ctx = candidate
                break
        # Keep default context sensible and fast (cap auto-picked ctx at 65536 unless overridden)
        chosen_ctx = min(chosen_ctx, 65536)

    est_kv = int(round((chosen_ctx / 1024.0) * kv_per_1k))
    est_total = weights_mib + compute_overhead_mib + est_kv

    fit_status: FitStatus = "full_vram"
    if est_total > budget_mib or chosen_ctx <= 24576:
        if est_total > budget_mib:
            fit_status = "tight_vram"
            notes.append(
                f"Contesto richiesto ({chosen_ctx}) stretto per la VRAM libera attuale; --fit on proteggerà da OOM."
            )
        elif remaining_for_kv < 3500:
            fit_status = "tight_vram"
            notes.append("Margine VRAM ridotto con desktop KDE attivo: evita app GPU pesanti in parallelo.")

    if use_mtp:
        notes.append(f"MTP Speculative Decoding attivo ({model.mtp_source}).")

    return RuntimePlan(
        model=model,
        fit=fit_status,
        ngl="all",
        ctx_size=chosen_ctx,
        kv_type=kv_type,
        use_mtp=use_mtp,
        cpu_threads=None,
        est_weights_mib=weights_mib,
        est_kv_mib=est_kv,
        est_total_vram_mib=est_total,
        available_vram_mib=budget_mib,
        notes=notes,
    )
