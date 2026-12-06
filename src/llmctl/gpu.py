"""Live NVIDIA GPU telemetry and dynamic VRAM/context planner."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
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

_CTX_LADDER = [131072, 114688, 98304, 81920, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 4096]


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
    use_vision: bool = False
    vision_on_cpu: bool = False
    use_lazy_ssd: bool = False
    override_tensors: list[str] = field(default_factory=list)
    moe_cache_mib: int = 0
    notes: list[str] = field(default_factory=list)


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


def _best_ctx_for_budget(
    model: ModelInfo,
    kv_type: str,
    remaining_for_kv: int,
    model_max_ctx: int,
    max_auto_ctx: int = 131072,
) -> tuple[int | None, int]:
    """Return (largest_fitting_ctx, est_kv_mib) or (None, min_kv_mib) if < 8192."""
    kv_per_1k = estimate_kv_mib_per_1k_tokens(model, kv_type=kv_type)
    min_kv = int(round((8192 / 1024.0) * kv_per_1k))
    if remaining_for_kv < min_kv:
        return None, min_kv

    cap = min(model_max_ctx, max_auto_ctx)
    chosen = 8192
    for candidate in _CTX_LADDER:
        if candidate > cap:
            continue
        needed = (candidate / 1024.0) * kv_per_1k
        if needed <= remaining_for_kv:
            chosen = candidate
            break
    return chosen, int(round((chosen / 1024.0) * kv_per_1k))


def plan_model_runtime(
    model: ModelInfo,
    gpu: GpuInfo | None,
    *,
    kv_type: str = "auto",
    ctx_override: int | None = None,
    enable_mtp: bool = True,
    enable_vision: bool = True,
    safety_margin_mib: int = 1024,
    cpu_threads: int = 16,
    use_total_vram_budget: bool = False,
) -> RuntimePlan:
    """Calculate optimal llama-server runtime parameters for a model on the detected GPU.

    When `kv_type="auto"`, selects `q8_0` if >= 96K context already fits comfortably,
    otherwise switches to FlashAttention-native symmetric `q4_0` to maximize context
    (e.g. 96K-128K on RTX 4090) without spilling out of VRAM.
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

    use_lazy_ssd = bool(model.has_ple)
    override_tensors: list[str] = []
    if use_lazy_ssd:
        override_tensors.append("per_layer_token_embd=CPU")
        if model.lazy_tensor_bytes > 0:
            notes.append(
                f"SSD/RAM Lazy Streaming attivo per PLE/Engram "
                f"({model.lazy_size_gib:.1f} GiB su NVMe/page-cache, {model.vram_weights_gib:.1f} GiB in VRAM)."
            )
        else:
            notes.append("SSD/RAM Lazy Streaming attivo (--load-mode mmap --lazy-mode on, per_layer_token_embd=CPU).")

    use_vision = bool(enable_vision and model.mmproj_path is not None and model.mmproj_path.exists())
    vision_on_cpu = False
    base_weights_mib = int(round(model.vram_weights_mib if use_lazy_ssd else model.size_mib))
    mm_mib = (
        int(round(model.mmproj_path.stat().st_size / (1024**2)))
        if (use_vision and model.mmproj_path is not None)
        else 0
    )
    mtp_sidecar_mib = (
        int(round(model.mtp_draft_path.stat().st_size / (1024**2)))
        if (enable_mtp and model.mtp_draft_path is not None and model.mtp_draft_path.exists())
        else 0
    )

    use_mtp = bool(enable_mtp and model.has_mtp)
    # Peak CUDA compute graph + activation workspace + MTP draft context KV (~224-450 MiB)
    if model.is_moe:
        compute_overhead_mib = 550 + (450 if use_mtp else 0)
    else:
        compute_overhead_mib = 900 + (350 if use_mtp else 0)

    # Decide whether to keep mmproj in GPU VRAM or offload it to CPU/RAM (--no-mmproj-offload).
    # Keeping mmproj on CPU costs 0 VRAM and only runs briefly when an image is sent!
    weights_mib = base_weights_mib + mtp_sidecar_mib
    if use_vision and mm_mib > 0:
        headroom_with_mm = budget_mib - (weights_mib + mm_mib) - compute_overhead_mib
        kv_96k_q4 = int(round((98304 / 1024.0) * estimate_kv_mib_per_1k_tokens(model, "q4_0")))
        if headroom_with_mm >= kv_96k_q4:
            weights_mib += mm_mib
            notes.append(f"Vision (mmproj) in VRAM: {model.mmproj_path.name} (+{mm_mib / 1024:.2f} GiB).")
        else:
            vision_on_cpu = True
            notes.append(
                f"Vision (mmproj) su CPU/RAM (--no-mmproj-offload, 0 VRAM): preserva {mm_mib / 1024:.2f} GiB per contesto e Full VRAM."
            )

    model_max_ctx = model.context_length if model.context_length > 0 else 131072
    remaining_for_kv = budget_mib - weights_mib - compute_overhead_mib
    # For tight-fitting full-VRAM models (e.g. 19.1 GiB MoE on 24 GiB 4090 with KDE),
    # allow borrowing up to half the safety margin (leaving >= 512 MiB free) while using
    # ngl="auto" so llama-server's --fit on remains active as an OOM safety net.
    borrowed_margin = False
    borrow = max(0, safety_margin_mib - 512)
    if remaining_for_kv < 256 and (budget_mib + borrow - weights_mib - compute_overhead_mib) >= 256:
        budget_mib += borrow
        remaining_for_kv = budget_mib - weights_mib - compute_overhead_mib
        borrowed_margin = True

    # Resolve "auto" KV cache quantization: prefer q8_0 if >= 98304 fits, else upgrade ctx with q4_0
    effective_kv = kv_type.lower()
    if effective_kv == "auto":
        q8_ctx, _ = _best_ctx_for_budget(model, "q8_0", remaining_for_kv, model_max_ctx)
        q4_ctx, _ = _best_ctx_for_budget(model, "q4_0", remaining_for_kv, model_max_ctx)

        if ctx_override is not None:
            needed_q8 = (min(ctx_override, model_max_ctx) / 1024.0) * estimate_kv_mib_per_1k_tokens(model, "q8_0")
            if needed_q8 <= remaining_for_kv:
                effective_kv = "q8_0"
            else:
                effective_kv = "q4_0"
                notes.append("KV cache auto-impostata a q4_0 per far rientrare il contesto richiesto in VRAM.")
        elif q8_ctx is not None and (q8_ctx >= 98304 or q8_ctx >= model_max_ctx):
            effective_kv = "q8_0"
        elif q4_ctx is not None and (q8_ctx is None or q4_ctx > q8_ctx):
            effective_kv = "q4_0"
            notes.append(
                f"KV cache auto-ottimizzata a q4_0 (FlashAttention nativo) per estendere il contesto a {q4_ctx:,} token in VRAM."
            )
        else:
            effective_kv = "q8_0"

    kv_per_1k = estimate_kv_mib_per_1k_tokens(model, kv_type=effective_kv)
    min_full_vram_kv = int(round((8192 / 1024.0) * kv_per_1k))

    if remaining_for_kv < min_full_vram_kv:
        # Model exceeds free VRAM -> Hybrid GPU+CPU offload with llama.cpp --fit on
        if model.is_moe and estimate_kv_mib_per_1k_tokens(model, "q4_0") <= 15.0:
            if kv_type.lower() == "auto":
                effective_kv = "q4_0"
                kv_per_1k = estimate_kv_mib_per_1k_tokens(model, effective_kv)
            chosen_ctx = ctx_override if ctx_override else min(65536, model_max_ctx)
        else:
            chosen_ctx = ctx_override if ctx_override else min(16384, model_max_ctx)
        est_kv = int(round((chosen_ctx / 1024.0) * kv_per_1k))
        moe_cache = 2048 if model.is_moe else 0
        if model.is_moe:
            notes.append(
                f"MoE parzialmente in RAM ({budget_mib / 1024:.1f} GiB VRAM utili): "
                f"attivi --fit on, --moe-cache-mib {moe_cache} e {cpu_threads} core fisici."
            )
        else:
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
            kv_type=effective_kv,
            use_mtp=use_mtp,
            cpu_threads=cpu_threads,
            est_weights_mib=weights_mib,
            est_kv_mib=est_kv,
            est_total_vram_mib=weights_mib + compute_overhead_mib + est_kv,
            available_vram_mib=budget_mib,
            use_vision=use_vision,
            vision_on_cpu=vision_on_cpu,
            use_lazy_ssd=use_lazy_ssd,
            override_tensors=override_tensors,
            moe_cache_mib=moe_cache,
            notes=notes,
        )

    # Full VRAM fits! Pick the largest comfortable context window.
    if ctx_override is not None:
        chosen_ctx = min(ctx_override, model_max_ctx)
        est_kv = int(round((chosen_ctx / 1024.0) * kv_per_1k))
    else:
        auto_ctx, est_kv = _best_ctx_for_budget(model, effective_kv, remaining_for_kv, model_max_ctx)
        chosen_ctx = auto_ctx or 8192

    est_total = weights_mib + compute_overhead_mib + est_kv

    fit_status: FitStatus = "full_vram"
    if borrowed_margin or est_total > budget_mib or chosen_ctx <= 24576:
        if est_total > budget_mib:
            fit_status = "tight_vram"
            notes.append(
                f"Contesto richiesto ({chosen_ctx}) stretto per la VRAM libera attuale; --fit on proteggerà da OOM."
            )
        elif borrowed_margin or remaining_for_kv < 3500:
            fit_status = "tight_vram"
            notes.append("Margine VRAM ridotto con desktop KDE attivo: evita app GPU pesanti in parallelo.")

    if use_mtp:
        notes.append(f"MTP Speculative Decoding attivo ({model.mtp_source}).")

    return RuntimePlan(
        model=model,
        fit=fit_status,
        ngl="auto" if fit_status == "tight_vram" else "all",
        ctx_size=chosen_ctx,
        kv_type=effective_kv,
        use_mtp=use_mtp,
        cpu_threads=None,
        est_weights_mib=weights_mib,
        est_kv_mib=est_kv,
        est_total_vram_mib=est_total,
        available_vram_mib=budget_mib,
        use_vision=use_vision,
        vision_on_cpu=vision_on_cpu,
        use_lazy_ssd=use_lazy_ssd,
        override_tensors=override_tensors,
        moe_cache_mib=0,
        notes=notes,
    )
