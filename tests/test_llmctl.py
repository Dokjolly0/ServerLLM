"""Unit tests for llmctl GGUF parser, VRAM planner, presets generator, and network helpers."""

from __future__ import annotations

import struct
from pathlib import Path

from llmctl.cli import (
    CLAUDE_SAFE_ALLOWED_TOOLS,
    build_claude_env,
    build_claude_permission_args,
    build_opencode_env,
)
from llmctl.config import AppConfig
from llmctl.gguf import GGUF_MAGIC, ModelInfo, discover_models, inspect_gguf, resolve_model
from llmctl.gpu import GpuInfo, GpuProcess, effective_gpu_for_planning, plan_model_runtime
from llmctl.monitor import LiveThroughputTracker, render_sparkline
from llmctl.presets import build_router_cmd, build_single_model_cmd, render_presets_ini
from llmctl.server import parse_prometheus_metrics, wrap_with_sleep_inhibit
from llmctl.service import render_systemd_unit
from llmctl.tailscale import TailscaleStatus, resolve_bind_host


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path, *, with_mtp_tensor: bool = True, block_count: int = 64) -> Path:
    """Create a minimal valid GGUF v3 file with metadata and tensor headers."""
    kvs: list[bytes] = []
    # general.architecture = "qwen35" (STRING = 8)
    kvs.append(_pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("qwen35"))
    # qwen35.block_count = 64 (UINT32 = 4)
    kvs.append(_pack_gguf_str("qwen35.block_count") + struct.pack("<II", 4, block_count))
    # qwen35.context_length = 262144 (UINT32 = 4)
    kvs.append(_pack_gguf_str("qwen35.context_length") + struct.pack("<II", 4, 262144))
    # qwen35.embedding_length = 5120 (UINT32 = 4)
    kvs.append(_pack_gguf_str("qwen35.embedding_length") + struct.pack("<II", 4, 5120))
    # qwen35.attention.head_count = 24 (UINT32 = 4)
    kvs.append(_pack_gguf_str("qwen35.attention.head_count") + struct.pack("<II", 4, 24))
    # qwen35.attention.head_count_kv = [0,0,0,4,...] hybrid array (ARRAY = 9, elem UINT32 = 4)
    kv_heads = [4 if (i + 1) % 4 == 0 else 0 for i in range(block_count)]
    kvs.append(
        _pack_gguf_str("qwen35.attention.head_count_kv")
        + struct.pack("<IIQ", 9, 4, len(kv_heads))
        + b"".join(struct.pack("<I", x) for x in kv_heads)
    )
    # qwen35.attention.key_length = 256 (UINT32 = 4)
    kvs.append(_pack_gguf_str("qwen35.attention.key_length") + struct.pack("<II", 4, 256))

    tensors = ["token_embd.weight", "blk.0.attn_q.weight"]
    if with_mtp_tensor:
        tensors.append(f"blk.{block_count}.mtp.fc.weight")

    tensor_bytes = bytearray()
    for tname in tensors:
        tensor_bytes += _pack_gguf_str(tname)
        tensor_bytes += struct.pack("<I", 2)  # n_dims
        tensor_bytes += struct.pack("<QQ", 5120, 5120)
        tensor_bytes += struct.pack("<IQ", 0, 0)  # ggml_type, offset

    header = GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    path.write_bytes(header + b"".join(kvs) + bytes(tensor_bytes))
    return path


def _mock_rtx_4090(used_mib: int = 2600) -> GpuInfo:
    total = 24564
    return GpuInfo(
        index=0,
        name="NVIDIA GeForce RTX 4090",
        total_mib=total,
        used_mib=used_mib,
        free_mib=total - used_mib,
        temperature_c=32,
        power_draw_w=30.0,
        power_limit_w=450.0,
        utilization_pct=5,
        persistence_mode=True,
        processes=[],
    )


def test_gguf_parser_detects_architecture_hybrid_kv_and_mtp(tmp_path: Path) -> None:
    p_mtp = _write_synthetic_gguf(tmp_path / "Qwen3.8-27B-Q4_K_P.gguf", with_mtp_tensor=True)
    info = inspect_gguf(p_mtp)
    assert info.parse_error is None
    assert info.architecture == "qwen35"
    assert info.quantization == "Q4_K_P"
    assert info.block_count == 64
    assert info.kv_layer_count == 16
    assert info.head_count_kv == 4
    assert info.effective_head_dim_k == 256
    assert info.is_hybrid_attention is True
    assert info.has_mtp is True

    p_no_mtp = _write_synthetic_gguf(tmp_path / "Llama-3-8B-Q8_0.gguf", with_mtp_tensor=False)
    info2 = inspect_gguf(p_no_mtp)
    assert info2.has_mtp is False
    assert info2.quantization == "Q8_0"


def test_vram_planner_rtx_4090_profiles(tmp_path: Path) -> None:
    gpu = _mock_rtx_4090(used_mib=2600)  # 21964 MiB free

    m_q4 = ModelInfo(
        model_id="Qwen3.8-27B-Q4_K_P",
        path=tmp_path / "q4.gguf",
        size_bytes=int(17.0 * 1024**3),
        architecture="qwen35",
        quantization="Q4_K_P",
        block_count=64,
        kv_layer_count=16,
        head_count_kv=4,
        key_length=256,
        context_length=262144,
        has_mtp=True,
        mtp_source="tensor:blk.64.mtp.fc.weight",
    )
    plan_q4 = plan_model_runtime(m_q4, gpu, kv_type="auto", cpu_threads=16)
    assert plan_q4.fit == "full_vram"
    assert plan_q4.ngl == "all"
    assert plan_q4.use_mtp is True
    assert plan_q4.kv_type == "q4_0"
    assert plan_q4.ctx_size >= 98304

    plan_q4_q8 = plan_model_runtime(m_q4, gpu, kv_type="q8_0", cpu_threads=16)
    assert plan_q4_q8.kv_type == "q8_0"
    assert plan_q4_q8.ctx_size >= 49152

    m_q8 = ModelInfo(
        model_id="Qwen3.8-27B-Q8_K_P",
        path=tmp_path / "q8.gguf",
        size_bytes=int(30.0 * 1024**3),
        architecture="qwen35",
        quantization="Q8_K_P",
        block_count=64,
        kv_layer_count=16,
        head_count_kv=4,
        key_length=256,
        context_length=262144,
        has_mtp=True,
    )
    plan_q8 = plan_model_runtime(m_q8, gpu, kv_type="q8_0", cpu_threads=16)
    assert plan_q8.fit == "hybrid"
    assert plan_q8.ngl == "auto"
    assert plan_q8.cpu_threads == 16
    assert plan_q8.use_mtp is False


def test_presets_ini_and_commands(tmp_path: Path) -> None:
    cfg = AppConfig(models_dir=str(tmp_path), llama_cpp_dir="/projects/ServerLLM/llama.cpp")
    gpu = _mock_rtx_4090()

    m1 = ModelInfo(
        model_id="Qwen-Q4_K_P",
        path=tmp_path / "Qwen-Q4_K_P.gguf",
        size_bytes=int(17.0 * 1024**3),
        block_count=64,
        kv_layer_count=16,
        head_count_kv=4,
        key_length=256,
        is_hybrid_attention=True,
        has_mtp=True,
    )
    m2 = ModelInfo(
        model_id="Other-Q4_K_M",
        path=tmp_path / "Other-Q4_K_M.gguf",
        size_bytes=int(8.0 * 1024**3),
        block_count=32,
        kv_layer_count=32,
        head_count_kv=8,
        key_length=128,
        is_hybrid_attention=False,
        has_mtp=False,
    )

    ini, plans = render_presets_ini([m1, m2], cfg, gpu, cache_ram_mib=24576)
    assert "version = 1" in ini
    assert "parallel = 1" in ini
    assert "cache-ram = 24576" in ini
    assert "reasoning-budget = 4096" in ini
    assert "no-reasoning-preserve = true" in ini
    assert "n-parallel" not in ini
    assert len(plans) == 2

    # MTP appears only under Qwen-Q4_K_P; cache-reuse appears only on non-hybrid Other-Q4_K_M
    qwen_section = ini.split("[Qwen-Q4_K_P]")[1].split("[Other-Q4_K_M]")[0]
    other_section = ini.split("[Other-Q4_K_M]")[1]
    assert "spec-type = draft-mtp" in qwen_section
    assert "cache-reuse" not in qwen_section
    assert "spec-type = draft-mtp" not in other_section
    assert "cache-reuse = 256" in other_section

    cmd_single = build_single_model_cmd(cfg, plans[0], host="127.0.0.1", port=8080, api_key="sk-test", cache_ram_mib=24576)
    assert "--spec-type" in cmd_single
    assert "draft-mtp" in cmd_single
    assert "--cache-ram" in cmd_single
    assert "24576" in cmd_single
    assert "--reasoning-budget" in cmd_single
    assert "4096" in cmd_single
    assert "--no-reasoning-preserve" in cmd_single
    assert "--cache-reuse" not in cmd_single
    assert "--parallel" in cmd_single

    # Overrides: unlimited reasoning (-1) and preserve_reasoning=True omit the protective defaults
    ini_unlim, _ = render_presets_ini([m1], cfg, gpu, reasoning_budget=-1, preserve_reasoning=True)
    assert "reasoning-budget" not in ini_unlim
    assert "no-reasoning-preserve" not in ini_unlim
    cmd_unlim = build_single_model_cmd(
        cfg, plans[0], host="127.0.0.1", port=8080, api_key="sk-test", reasoning_budget=-1, preserve_reasoning=True
    )
    assert "--reasoning-budget" not in cmd_unlim
    assert "--no-reasoning-preserve" not in cmd_unlim
    cmd_off = build_single_model_cmd(cfg, plans[0], host="127.0.0.1", port=8080, api_key="sk-test", reasoning_budget=0)
    assert cmd_off[cmd_off.index("--reasoning-budget") + 1] == "0"

    cmd_router = build_router_cmd(cfg, tmp_path / "presets.ini", host="127.0.0.1,100.74.249.108", port=8080, api_key="sk-test")
    assert "--models-preset" in cmd_router
    assert "--models-max" in cmd_router


def test_resolve_bind_host_and_model_lookup(tmp_path: Path) -> None:
    ts = TailscaleStatus(installed=True, running=True, ipv4="100.74.249.108", dns_name="pc-4090-fedora.tail.ts.net")
    assert resolve_bind_host("local", ts) == ("127.0.0.1", None)
    assert resolve_bind_host("tailscale", ts) == ("127.0.0.1", None)
    assert resolve_bind_host("tailscale-bind", ts) == ("127.0.0.1,100.74.249.108", None)
    assert resolve_bind_host("lan", ts) == ("0.0.0.0", None)

    models = [
        ModelInfo(model_id="Qwen3.8-27B-Q4_K_P", path=tmp_path / "q4.gguf", size_bytes=10),
        ModelInfo(model_id="Qwen3.8-27B-Q5_K_P", path=tmp_path / "q5.gguf", size_bytes=10),
    ]
    assert resolve_model("q4", models) == models[0]
    assert resolve_model("q5", models) == models[1]
    assert resolve_model("qwen", models) is None  # ambiguous


def test_prometheus_metrics_and_live_tps_tracker() -> None:
    raw = """
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed
llamacpp:tokens_predicted_total 240
llamacpp:predicted_tokens_seconds 74.5
llamacpp:spec_decode_num_draft_tokens_total 100
llamacpp:spec_decode_num_accepted_tokens_total 78
llamacpp:requests_processing 1
"""
    m = parse_prometheus_metrics(raw)
    assert m["llamacpp:tokens_predicted_total"] == 240.0
    assert m["llamacpp:predicted_tokens_seconds"] == 74.5
    assert m["llamacpp:spec_decode_num_accepted_tokens_total"] == 78.0

    tracker = LiveThroughputTracker()
    slot_t0 = [{"id": 0, "id_task": 7, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 50, "next_token": [{"n_decoded": 10}]}]
    slot_t1 = [{"id": 0, "id_task": 7, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 50, "next_token": [{"n_decoded": 45}]}]
    tracker.update(slot_t0, m, now=100.0)
    tracker.update(slot_t1, m, now=100.5)
    assert tracker.is_generating is True
    assert round(tracker.live_gen_tps, 1) == 70.0
    assert len(render_sparkline(list(tracker.history))) == 2


def test_sleep_inhibit_wrapper_and_systemd_unit(tmp_path: Path) -> None:
    base = ["/usr/bin/llama-server", "--port", "8080"]
    unwrapped, mode_off = wrap_with_sleep_inhibit(base, enabled=False)
    assert unwrapped == base
    assert mode_off == "off"

    wrapped, mode_on = wrap_with_sleep_inhibit(base, enabled=True, probe=False)
    assert wrapped[-2:] == ["--port", "8080"]
    assert mode_on != "off"
    assert "systemd" in mode_on

    cfg = AppConfig()
    unit = render_systemd_unit(
        cfg, tmp_path / "presets.ini", host="127.0.0.1", port=8080, api_key="sk", idle_seconds=1800
    )
    assert "systemd-inhibit --what=sleep:idle" in unit


def test_qwen4_moe_ple_ssd_streaming_and_moe_cache(tmp_path: Path) -> None:
    # Build synthetic Qwen4-35B-A3B GGUF header with a 18 GiB FP8 per_layer_token_embd.weight
    # (1024 * 18_874_368 * 1 byte = 18 GiB) + 128 experts + MTP
    ple_rows = 18 * 1024 * 1024  # 18,874,368 rows * 1024 cols * 1B (F8_E4M3=43) = 18 GiB
    kvs = [
        _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("qwen4exp"),
        _pack_gguf_str("qwen4exp.block_count") + struct.pack("<II", 4, 48),
        _pack_gguf_str("qwen4exp.context_length") + struct.pack("<II", 4, 262144),
        _pack_gguf_str("qwen4exp.attention.head_count") + struct.pack("<II", 4, 16),
        _pack_gguf_str("qwen4exp.attention.head_count_kv") + struct.pack("<II", 4, 4),
        _pack_gguf_str("qwen4exp.attention.key_length") + struct.pack("<II", 4, 128),
        _pack_gguf_str("qwen4exp.full_attention_interval") + struct.pack("<II", 4, 4),
        _pack_gguf_str("qwen4exp.expert_count") + struct.pack("<II", 4, 128),
        _pack_gguf_str("qwen4exp.expert_used_count") + struct.pack("<II", 4, 8),
        _pack_gguf_str("qwen4exp.nextn_predict_layers") + struct.pack("<II", 4, 1),
    ]
    tensors_spec = [
        ("token_embd.weight", [2048, 151936], 12),
        ("per_layer_token_embd.weight", [1024, ple_rows], 43),  # GGML_TYPE_F8_E4M3
    ]
    tensor_bytes = bytearray()
    for tname, dims, gtype in tensors_spec:
        tensor_bytes += _pack_gguf_str(tname)
        tensor_bytes += struct.pack("<I", len(dims))
        for d in dims:
            tensor_bytes += struct.pack("<Q", d)
        tensor_bytes += struct.pack("<IQ", gtype, 0)

    p = tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf"
    header = GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors_spec), len(kvs))
    p.write_bytes(header + b"".join(kvs) + bytes(tensor_bytes))

    # Simulate 36.0 GiB total on disk -> 18.0 GiB lazy PLE on SSD + 18.0 GiB resident MoE in VRAM
    info = inspect_gguf(p, total_size_bytes=36 * 1024**3)
    assert info.parse_error is None
    assert info.architecture == "qwen4exp"
    assert info.is_moe is True
    assert info.is_hybrid_attention is True
    assert info.has_ple is True
    assert info.has_mtp is True
    assert round(info.lazy_size_gib, 1) == 18.0
    assert round(info.vram_weights_gib, 1) == 18.0

    # More free VRAM must never yield a smaller context for the same KV type (margin borrowing
    # used to be all-or-nothing, so the context dropped right above the borrowing threshold).
    last: dict[str, int] = {}
    for used in range(6000, 0, -25):
        swept = plan_model_runtime(info, _mock_rtx_4090(used_mib=used), kv_type="auto", cpu_threads=16)
        if swept.fit == "hybrid":
            continue
        assert swept.ctx_size >= last.get(swept.kv_type, 0), (used, swept.kv_type, swept.ctx_size)
        last[swept.kv_type] = swept.ctx_size

    gpu = _mock_rtx_4090(used_mib=2200)  # 22.3 GiB free
    plan_q4 = plan_model_runtime(info, gpu, kv_type="auto", cpu_threads=16)
    assert plan_q4.fit in ("full_vram", "tight_vram")
    assert plan_q4.ngl == "all"
    assert plan_q4.use_lazy_ssd is True
    assert plan_q4.override_tensors == ["per_layer_token_embd=CPU"]
    assert plan_q4.use_mtp is True
    assert plan_q4.ctx_size >= 65536

    cfg = AppConfig(models_dir=str(tmp_path), llama_cpp_dir="/projects/ServerLLM/llama.cpp")
    cmd = build_single_model_cmd(cfg, plan_q4, host="127.0.0.1", port=8080, api_key="sk")
    assert "--load-mode" in cmd and "mmap" in cmd
    assert "--lazy-mode" in cmd and "on" in cmd
    assert "--override-tensor" in cmd and "per_layer_token_embd=CPU" in cmd
    assert "--cache-reuse" not in cmd
    # llama.cpp aborts --fit with tensor overrides: llmctl must disable it explicitly, not claim OOM protection
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert "--fit-target" not in cmd
    assert not any("--fit on" in n for n in plan_q4.notes)

    # If resident weights exceed 24 GiB (e.g. Q6_K = 53 GiB total, 35 GiB resident), enable --moe-cache-mib and 96K ctx
    info_q6 = inspect_gguf(p, total_size_bytes=53 * 1024**3)
    plan_q6 = plan_model_runtime(info_q6, gpu, kv_type="auto", cpu_threads=16)
    assert plan_q6.fit == "hybrid"
    assert plan_q6.use_lazy_ssd is True
    assert plan_q6.moe_cache_mib == 2048
    assert plan_q6.kv_type == "q4_0"
    assert plan_q6.ctx_size == 98304
    cmd_q6 = build_single_model_cmd(cfg, plan_q6, host="127.0.0.1", port=8080, api_key="sk")
    assert "--moe-cache-mib" in cmd_q6 and "2048" in cmd_q6
    # Hybrid placement needs --fit, so the PLE override is dropped and --fit stays on
    assert plan_q6.override_tensors == []
    assert "--override-tensor" not in cmd_q6
    assert cmd_q6[cmd_q6.index("--fit") + 1] == "on"

    # On tighter VRAM (< 16 GiB budget), hybrid MoE safely falls back to 64K
    tight_gpu = _mock_rtx_4090(used_mib=10500)
    plan_q6_small = plan_model_runtime(info_q6, tight_gpu, kv_type="auto", cpu_threads=16)
    assert plan_q6_small.fit == "hybrid"
    assert plan_q6_small.ctx_size == 65536


def test_effective_gpu_reclaims_active_llama_server_vram() -> None:
    gpu = _mock_rtx_4090(used_mib=23200)
    gpu.processes = [
        GpuProcess(pid=1234, name="kwin_wayland", used_mib=400),
        GpuProcess(pid=41040, name="/projects/ServerLLM/llama.cpp/build/bin/llama-server", used_mib=20006),
    ]
    eff = effective_gpu_for_planning(gpu, llama_pid=41040)
    assert eff is not None
    assert eff.free_mib == gpu.free_mib + 20006
    assert eff.used_mib == gpu.used_mib - 20006
    assert len(eff.processes) == 1
    # Original object unchanged
    assert gpu.used_mib == 23200
    assert effective_gpu_for_planning(gpu, llama_pid=None) is gpu


def test_root_mmproj_matching_and_vision_toggle(tmp_path: Path) -> None:
    _write_synthetic_gguf(tmp_path / "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf")
    mm = tmp_path / "mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
    mm.write_bytes(b"\x00" * 1024)

    found = discover_models(tmp_path)
    assert len(found) == 1
    assert found[0].mmproj_path == mm

    gpu = _mock_rtx_4090()
    cfg = AppConfig(models_dir=str(tmp_path), llama_cpp_dir="/projects/ServerLLM/llama.cpp")
    p_on = plan_model_runtime(found[0], gpu, enable_vision=True)
    p_off = plan_model_runtime(found[0], gpu, enable_vision=False)
    assert p_on.use_vision is True
    assert p_off.use_vision is False
    cmd_on = build_single_model_cmd(cfg, p_on, host="127.0.0.1", port=8080, api_key="sk")
    assert "--mmproj" in cmd_on
    assert "--mmproj" not in build_single_model_cmd(cfg, p_off, host="127.0.0.1", port=8080, api_key="sk")

    # Tight VRAM model with 850 MiB mmproj should automatically offload mmproj to CPU (--no-mmproj-offload)
    tight_model = ModelInfo(
        model_id="Qwen4-35B-A3B-UD-IQ4_XS",
        path=tmp_path / "q4.gguf",
        size_bytes=int(29.8 * 1024**3),
        lazy_tensor_bytes=int(10.7 * 1024**3),
        has_ple=True,
        mmproj_path=mm,
        block_count=41,
        kv_layer_count=10,
        head_count_kv=2,
        key_length=256,
        expert_count=256,
        has_mtp=True,
    )
    # Create ~860 MiB sparse file for realistic mmproj size check
    mm_big = tmp_path / "mmproj-big.gguf"
    with open(mm_big, "wb") as fh:
        fh.truncate(860 * 1024 * 1024)
    tight_model.mmproj_path = mm_big
    p_tight = plan_model_runtime(tight_model, _mock_rtx_4090(used_mib=3000), enable_vision=True)
    assert p_tight.use_vision is True
    assert p_tight.vision_on_cpu is True
    assert p_tight.fit in ("full_vram", "tight_vram")
    cmd_tight = build_single_model_cmd(cfg, p_tight, host="127.0.0.1", port=8080, api_key="sk")
    assert "--mmproj" in cmd_tight and "--no-mmproj-offload" in cmd_tight


def test_tokens_per_sec_estimates_are_physically_ordered(tmp_path: Path) -> None:
    gpu = _mock_rtx_4090(used_mib=2500)
    dense_q4 = ModelInfo(
        model_id="Dense-27B-Q4",
        path=tmp_path / "d4.gguf",
        size_bytes=int(16.7 * 1024**3),
        block_count=65,
        kv_layer_count=16,
        head_count_kv=4,
        key_length=256,
        has_mtp=True,
    )
    dense_q8 = ModelInfo(
        model_id="Dense-27B-Q8",
        path=tmp_path / "d8.gguf",
        size_bytes=int(29.3 * 1024**3),
        block_count=65,
        kv_layer_count=16,
        head_count_kv=4,
        key_length=256,
    )
    moe_q4 = ModelInfo(
        model_id="MoE-35B-A3B-IQ4",
        path=tmp_path / "m4.gguf",
        size_bytes=int(29.8 * 1024**3),
        lazy_tensor_bytes=int(10.7 * 1024**3),
        has_ple=True,
        block_count=41,
        kv_layer_count=10,
        head_count_kv=2,
        key_length=256,
        expert_count=256,
        expert_used_count=8,
        has_mtp=True,
    )

    p_d4 = plan_model_runtime(dense_q4, gpu)
    p_d8 = plan_model_runtime(dense_q8, gpu)
    p_m4 = plan_model_runtime(moe_q4, gpu)

    assert 50.0 <= p_d4.est_tps <= 85.0
    assert 3.0 <= p_d8.est_tps <= 15.0
    assert p_m4.est_tps > p_d4.est_tps > p_d8.est_tps


def test_build_claude_env_is_isolated() -> None:
    base = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-real-cloud-key"}
    env = build_claude_env(
        "http://127.0.0.1:8080/",
        "Qwen4-35B-A3B-UD-IQ4_XS",
        "sk-tailnet-local",
        ctx_size=65536,
        base_env=base,
    )
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8080"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-tailnet-local"
    assert "ANTHROPIC_API_KEY" not in env
    assert env["ANTHROPIC_MODEL"] == "Qwen4-35B-A3B-UD-IQ4_XS"
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "Qwen4-35B-A3B-UD-IQ4_XS"
    assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "Qwen4-35B-A3B-UD-IQ4_XS"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    # Verify tiered output caps across context sizes
    env_96k = build_claude_env("http://127.0.0.1:8080", "Qwen4-35B-A3B-UD-IQ4_XS", "sk", ctx_size=98304, base_env=base)
    assert env_96k["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "12288"
    env_128k = build_claude_env("http://127.0.0.1:8080", "Qwen4-35B-A3B-UD-IQ4_XS", "sk", ctx_size=131072, base_env=base)
    assert env_128k["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "16384"
    # Original environment dict untouched
    assert base["ANTHROPIC_API_KEY"] == "sk-real-cloud-key"


def test_build_opencode_env_is_isolated() -> None:
    import json

    base = {"PATH": "/usr/bin"}
    env = build_opencode_env(
        "http://127.0.0.1:8080",
        ["Qwen4-35B-A3B-UD-IQ4_XS", "Qwen3.8-27B-Q4_K_P"],
        "Qwen4-35B-A3B-UD-IQ4_XS",
        "sk-tailnet-local",
        ctx_size=65536,
        base_env=base,
    )
    assert "OPENCODE_CONFIG_CONTENT" in env
    assert "OPENCODE_CONFIG_CONTENT" not in base
    cfg = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert cfg["model"] == "llmctl/Qwen4-35B-A3B-UD-IQ4_XS"
    prov = cfg["provider"]["llmctl"]
    assert prov["options"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert prov["options"]["apiKey"] == "sk-tailnet-local"
    assert set(prov["models"].keys()) == {"Qwen4-35B-A3B-UD-IQ4_XS", "Qwen3.8-27B-Q4_K_P"}
    assert prov["models"]["Qwen4-35B-A3B-UD-IQ4_XS"]["limit"]["context"] == 65536


def test_build_claude_permission_args() -> None:
    safe_args = build_claude_permission_args("safe")
    assert safe_args[:2] == ["--permission-mode", "acceptEdits"]
    assert safe_args[2] == "--allowedTools"
    tools = safe_args[3].split(",")
    assert "Bash(python3 *)" in tools
    assert "Bash(rm -rf __pycache__*)" in tools
    assert "Bash(git status*)" in tools
    assert len(tools) == len(CLAUDE_SAFE_ALLOWED_TOOLS)
    # Ensure broad destructive commands are never whitelisted
    assert "Bash(rm -rf *)" not in tools
    assert "Bash(sudo *)" not in tools

    assert build_claude_permission_args("all") == ["--dangerously-skip-permissions"]
    assert build_claude_permission_args("ask") == ["--permission-mode", "manual"]

    # Explicit user permission flag in extra args disables automatic injection
    assert build_claude_permission_args("safe", ["--permission-mode", "plan"]) == []
    assert build_claude_permission_args("safe", ["--dangerously-skip-permissions"]) == []









def test_sleep_inhibit_denied_by_polkit_falls_back(monkeypatch) -> None:
    import llmctl.server as server_mod

    monkeypatch.setattr(server_mod.shutil, "which", lambda name: "/usr/bin/systemd-inhibit" if name == "systemd-inhibit" else None)
    monkeypatch.setattr(server_mod, "probe_systemd_inhibit", lambda _bin: (False, "Access denied"))
    base = ["/usr/bin/llama-server", "--port", "8080"]
    cmd, mode = server_mod.wrap_with_sleep_inhibit(base, enabled=True)
    assert cmd == base
    assert mode == server_mod.SLEEP_INHIBIT_DENIED
    assert not server_mod.sleep_inhibit_active(mode)
    assert server_mod.sleep_inhibit_active("systemd")
    assert not server_mod.sleep_inhibit_active("off")


def test_tailscale_serve_skipped_when_https_disabled(monkeypatch) -> None:
    import llmctl.tailscale as ts_mod

    status = ts_mod.TailscaleStatus(installed=True, running=True, backend_state="Running", ipv4="100.64.0.1", https_enabled=False)
    monkeypatch.setattr(ts_mod, "get_tailscale_status", lambda: status)

    def _no_serve(*_a, **_k):
        raise AssertionError("tailscale serve must not run without HTTPS")

    monkeypatch.setattr(ts_mod.subprocess, "run", _no_serve)
    ok, msg = ts_mod.enable_tailscale_serve(8080)
    assert not ok
    assert "tailscale-bind" in msg


def test_tailscale_status_reads_cert_domains(monkeypatch) -> None:
    import json as _json
    import subprocess as _sp

    import llmctl.tailscale as ts_mod

    payload = {
        "BackendState": "Running",
        "Self": {"TailscaleIPs": ["100.64.0.1"], "DNSName": "box.tail.ts.net.", "HostName": "box"},
        "CertDomains": ["box.tail.ts.net"],
    }
    monkeypatch.setattr(ts_mod.shutil, "which", lambda _n: "/usr/bin/tailscale")
    monkeypatch.setattr(
        ts_mod.subprocess, "run",
        lambda *a, **k: _sp.CompletedProcess(a[0], 0, stdout=_json.dumps(payload), stderr=""),
    )
    assert ts_mod.get_tailscale_status().https_enabled
    payload.pop("CertDomains")
    assert not ts_mod.get_tailscale_status().https_enabled
