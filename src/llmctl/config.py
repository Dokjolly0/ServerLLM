"""Persistent configuration and runtime state for llmctl."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "llmctl"
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "llmctl"
CONFIG_FILE = CONFIG_DIR / "config.toml"
STATE_FILE = STATE_DIR / "state.json"
BENCHMARKS_FILE = STATE_DIR / "benchmarks.json"
LOG_FILE = STATE_DIR / "llama-server.log"
PRESETS_FILE = CONFIG_DIR / "presets.ini"


def detect_physical_cores() -> int:
    """Detect physical CPU core count on Linux (avoids SMT oversubscription)."""
    try:
        cores: set[tuple[str, str]] = set()
        phys_id = ""
        core_id = ""
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()
                elif not line.strip() and phys_id != "" and core_id != "":
                    cores.add((phys_id, core_id))
                    phys_id = ""
                    core_id = ""
        if cores:
            return len(cores)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def detect_cache_ram_mib() -> int:
    """Auto-size llama-server --cache-ram from total system RAM (~50%, 4..32 GiB)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    total_mib = kb // 1024
                    # Use ~50% of system RAM, snapped to 4 GiB increments, capped at 32 GiB
                    target = int(total_mib * 0.50)
                    snapped = (target // 4096) * 4096
                    return max(4096, min(32768, snapped if snapped >= 4096 else 4096))
    except (OSError, ValueError):
        pass
    return 8192


@dataclass
class AppConfig:
    models_dir: str = str(Path.home() / "llm")
    llama_cpp_dir: str = "/projects/ServerLLM/llama.cpp"
    port: int = 8080
    tailscale_https_port: int = 443
    api_key: str = "sk-tailnet-local"
    default_expose: str = "local"  # local | tailscale | tailscale-bind | lan
    idle_unload_seconds: int = 1800
    kv_cache_type: str = "auto"  # auto | q8_0 | q4_0 | f16 | bf16
    cache_ram_mib: int = field(default_factory=detect_cache_ram_mib)
    batch_size: int = 2048
    ubatch_size: int = 512
    parallel: int = 1
    cache_reuse: int = 256
    spec_draft_n_max: int = 4
    spec_draft_p_min: float = 0.8
    vram_safety_margin_mib: int = 1024
    cpu_threads: int = field(default_factory=detect_physical_cores)
    enable_mtp: bool = True
    enable_vision: bool = True
    prevent_sleep: bool = True
    reasoning_budget: int = 4096  # -1 = unlimited, 0 = disabled, N > 0 = max thinking tokens
    preserve_reasoning: bool = False  # False -> --no-reasoning-preserve (prevents context bloat)

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser()

    @property
    def llama_cpp_path(self) -> Path:
        return Path(self.llama_cpp_dir).expanduser()

    @property
    def llama_server_bin(self) -> Path:
        return self.llama_cpp_path / "build" / "bin" / "llama-server"

    @property
    def llama_bench_bin(self) -> Path:
        return self.llama_cpp_path / "build" / "bin" / "llama-bench"


@dataclass
class RuntimeState:
    pid: int | None = None
    mode: str = "single"  # single | router
    model_id: str | None = None
    model_path: str | None = None
    host: str = "127.0.0.1"
    port: int = 8080
    expose: str = "local"  # local | tailscale | tailscale-bind | lan
    tailscale_https_port: int = 443
    tailscale_url: str | None = None
    api_key: str = ""
    presets_path: str | None = None
    prevent_sleep: bool = True
    sleep_inhibit: str = "off"
    command: list[str] = field(default_factory=list)
    started_at: str | None = None
    log_file: str = str(LOG_FILE)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def load_config(path: Path = CONFIG_FILE) -> AppConfig:
    cfg = AppConfig()
    if not path.exists():
        return cfg
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except Exception:
        return cfg

    valid_fields = set(AppConfig.__dataclass_fields__.keys())
    for key, val in data.items():
        if key in valid_fields:
            setattr(cfg, key, val)
    return cfg


def save_config(cfg: AppConfig, path: Path = CONFIG_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# llmctl configuration", ""]
    for key, val in asdict(cfg).items():
        lines.append(f"{key} = {_format_toml_value(val)}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_state(path: Path = STATE_FILE) -> RuntimeState | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid_fields = set(RuntimeState.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return RuntimeState(**filtered)
    except Exception:
        return None


def save_state(state: RuntimeState, path: Path = STATE_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    return path


def clear_state(path: Path = STATE_FILE) -> None:
    if path.exists():
        path.unlink()


def load_benchmarks(path: Path = BENCHMARKS_FILE) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_benchmark(model_id: str, gen_tps: float, prompt_tps: float = 0.0, path: Path = BENCHMARKS_FILE) -> None:
    data = load_benchmarks(path)
    data[model_id] = {
        "gen_tps": round(float(gen_tps), 1),
        "prompt_tps": round(float(prompt_tps), 1),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
