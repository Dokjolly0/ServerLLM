"""Process management and HTTP API client for llama-server."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmctl.config import LOG_FILE, RuntimeState, clear_state, load_state, save_state
from llmctl.tailscale import disable_tailscale_serve


def _read_proc_cmdline(pid: int) -> str:
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.exists():
        return ""
    try:
        return cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _child_pids(pid: int) -> list[int]:
    children: list[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.is_dir():
        return children
    try:
        for tid_dir in task_dir.iterdir():
            cfile = tid_dir / "children"
            if cfile.exists():
                raw = cfile.read_text(encoding="utf-8", errors="replace").strip()
                for tok in raw.split():
                    if tok.isdigit():
                        children.append(int(tok))
    except OSError:
        pass
    return children


def find_llama_server_pid(root_pid: int | None, _depth: int = 0) -> int | None:
    """Resolve the actual llama-server PID even when wrapped in systemd-inhibit / kde-inhibit."""
    if not root_pid or root_pid <= 0 or _depth > 5:
        return None
    if _read_proc_comm(root_pid) == "llama-server":
        return root_pid
    for child in _child_pids(root_pid):
        found = find_llama_server_pid(child, _depth=_depth + 1)
        if found is not None:
            return found
    return None


def is_pid_llama_server(pid: int | None) -> bool:
    """Verify PID exists and either is llama-server or wraps llama-server."""
    if not pid or pid <= 0:
        return False
    if find_llama_server_pid(pid) is not None:
        return True
    cmdline = _read_proc_cmdline(pid)
    return "llama-server" in cmdline


SLEEP_INHIBIT_DENIED = "denied"


def sleep_inhibit_active(mode: str | None) -> bool:
    """True when the recorded inhibit mode means system sleep is actually blocked."""
    return bool(mode) and mode not in ("off", SLEEP_INHIBIT_DENIED)


def probe_systemd_inhibit(systemd_inhibit: str) -> tuple[bool, str]:
    """Check whether logind/polkit lets this session take a sleep:idle block lock.

    Over SSH (remote, non-seat session) polkit requires interactive auth for
    org.freedesktop.login1.inhibit-block-sleep and systemd-inhibit exits 1,
    which would otherwise kill the wrapped llama-server before it starts.
    """
    try:
        res = subprocess.run(
            [
                systemd_inhibit,
                "--what=sleep:idle",
                "--who=llmctl",
                "--why=llmctl permission probe",
                "--mode=block",
                "true",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or f"exit code {res.returncode}"
    return True, ""


def wrap_with_sleep_inhibit(
    cmd: list[str], *, enabled: bool = True, probe: bool = True
) -> tuple[list[str], str]:
    """Wrap command with systemd-inhibit (and kde-inhibit on KDE Plasma) to prevent system sleep.

    When ``probe`` is set and logind refuses the lock (e.g. SSH session without a
    polkit rule), systemd-inhibit is skipped and the mode is reported as
    ``SLEEP_INHIBIT_DENIED`` instead of letting the launch fail.
    """
    if not enabled:
        return list(cmd), "off"

    prefix: list[str] = []
    modes: list[str] = []
    denied = False

    systemd_inhibit = shutil.which("systemd-inhibit")
    if systemd_inhibit:
        allowed = True
        if probe:
            allowed, _ = probe_systemd_inhibit(systemd_inhibit)
        if allowed:
            prefix.extend([
                systemd_inhibit,
                "--what=sleep:idle",
                "--who=llmctl",
                "--why=llama-server is running",
                "--mode=block",
            ])
            modes.append("systemd")
        else:
            denied = True

    kde_inhibit = shutil.which("kde-inhibit")
    has_kde_session = bool(
        os.environ.get("DBUS_SESSION_BUS_ADDRESS")
        and (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))
    )
    if kde_inhibit and has_kde_session:
        prefix.extend([kde_inhibit, "--power"])
        modes.append("kde")

    if not modes:
        return list(cmd), SLEEP_INHIBIT_DENIED if denied else "off"
    return prefix + list(cmd), "+".join(modes)


def get_running_state() -> RuntimeState | None:
    """Return RuntimeState only if the tracked llama-server process is alive."""
    state = load_state()
    if state and is_pid_llama_server(state.pid):
        return state
    return None


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    cuda_lib = "/usr/local/cuda/lib64"
    if Path(cuda_lib).is_dir():
        existing = env.get("LD_LIBRARY_PATH", "")
        if cuda_lib not in existing.split(":"):
            env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{existing}" if existing else cuda_lib
    return env


def _http_request(
    port: int,
    path: str,
    *,
    method: str = "GET",
    api_key: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw) if raw else {"error": str(exc)}
        except json.JSONDecodeError:
            return exc.code, {"error": raw or str(exc)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"error": str(exc)}


def api_health(port: int, api_key: str = "") -> tuple[int, Any]:
    return _http_request(port, "/health", api_key=api_key, timeout=2.0)


def api_models(port: int, api_key: str = "") -> tuple[int, Any]:
    code, data = _http_request(port, "/models", api_key=api_key, timeout=3.0)
    if code == 200:
        return code, data
    return _http_request(port, "/v1/models", api_key=api_key, timeout=3.0)


def api_slots(port: int, api_key: str = "") -> tuple[int, Any]:
    return _http_request(port, "/slots", api_key=api_key, timeout=3.0)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus exposition text into {metric_name: float_value}."""
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        # Only keep unlabeled metric or sum if labeled
        if "{" not in parts[0]:
            metrics[name] = val
    return metrics


def api_metrics(port: int, api_key: str = "") -> tuple[int, dict[str, float]]:
    """Fetch and parse Prometheus metrics from llama-server /metrics."""
    url = f"http://127.0.0.1:{port}/metrics"
    headers = {"Accept": "text/plain"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, parse_prometheus_metrics(raw)
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, {}


def api_load_model(port: int, model_id: str, api_key: str = "") -> tuple[int, Any]:
    return _http_request(
        port,
        "/models/load",
        method="POST",
        api_key=api_key,
        payload={"model": model_id},
        timeout=120.0,
    )


def api_unload_model(port: int, model_id: str, api_key: str = "") -> tuple[int, Any]:
    return _http_request(
        port,
        "/models/unload",
        method="POST",
        api_key=api_key,
        payload={"model": model_id},
        timeout=30.0,
    )


def api_unload_all(port: int, api_key: str = "") -> tuple[list[str], list[str]]:
    """Unload every loaded/sleeping/loading model in router mode."""
    unloaded: list[str] = []
    errors: list[str] = []
    code, data = api_models(port, api_key=api_key)
    if code != 200 or not isinstance(data, dict):
        return unloaded, [f"Impossibile leggere /models (HTTP {code})"]

    for item in data.get("data") or []:
        mid = item.get("id")
        status_val = (item.get("status") or {}).get("value")
        if mid and status_val in ("loaded", "loading", "sleeping"):
            ucode, uresp = api_unload_model(port, mid, api_key=api_key)
            if ucode == 200:
                unloaded.append(mid)
            else:
                errors.append(f"{mid}: HTTP {ucode} ({uresp})")
    return unloaded, errors


def api_test_chat(
    port: int,
    model_id: str,
    api_key: str = "",
    prompt: str = "Rispondi brevemente in italiano: 2+2 fa?",
    max_tokens: int = 64,
) -> tuple[int, Any, float]:
    """Send a quick chat completion request and return (status_code, json, elapsed_s)."""
    t0 = time.perf_counter()
    code, data = _http_request(
        port,
        "/v1/chat/completions",
        method="POST",
        api_key=api_key,
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        },
        timeout=180.0,
    )
    elapsed = time.perf_counter() - t0
    return code, data, elapsed


def tail_log(log_path: Path = LOG_FILE, lines: int = 40) -> str:
    if not log_path.exists():
        return ""
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


def start_background(
    cmd: list[str],
    state: RuntimeState,
    *,
    wait_timeout: float = 90.0,
    log_path: Path = LOG_FILE,
) -> tuple[bool, str]:
    """Spawn llama-server detached in the background (with optional sleep inhibit) and wait until ready."""
    launch_cmd, inhibit_mode = wrap_with_sleep_inhibit(cmd, enabled=state.prevent_sleep)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "wb")
    try:
        proc = subprocess.Popen(
            launch_cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=_build_env(),
        )
    finally:
        log_fh.close()

    state.pid = proc.pid
    state.command = list(cmd)
    state.sleep_inhibit = inhibit_mode
    state.log_file = str(log_path)
    state.started_at = datetime.now(timezone.utc).isoformat()
    save_state(state)

    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            clear_state()
            return False, f"llama-server terminato prematuramente (exit code {rc})."

        hcode, _ = api_health(state.port, api_key=state.api_key)
        if hcode == 200:
            return True, "Server pronto."
        if state.mode == "router":
            mcode, _ = api_models(state.port, api_key=state.api_key)
            if mcode == 200:
                return True, "Router server pronto."
        time.sleep(0.5)

    return True, f"Server avviato (PID {proc.pid}), ancora in caricamento — controlla `llmctl logs -f`."


def start_foreground(cmd: list[str], state: RuntimeState) -> int:
    """Run llama-server attached to the current terminal with clean Ctrl+C cleanup."""
    launch_cmd, inhibit_mode = wrap_with_sleep_inhibit(cmd, enabled=state.prevent_sleep)
    state.command = list(cmd)
    state.sleep_inhibit = inhibit_mode
    state.started_at = datetime.now(timezone.utc).isoformat()
    proc = subprocess.Popen(launch_cmd, env=_build_env(), start_new_session=True)
    state.pid = proc.pid
    save_state(state)

    def _forward_signal(signum: int, _frame: Any) -> None:
        target = find_llama_server_pid(proc.pid) or proc.pid
        try:
            os.kill(target, signum)
        except OSError:
            pass

    old_int = signal.signal(signal.SIGINT, _forward_signal)
    old_term = signal.signal(signal.SIGTERM, _forward_signal)
    try:
        return proc.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        if state.expose == "tailscale":
            disable_tailscale_serve(https_port=state.tailscale_https_port)
        clear_state()


def stop_server(*, disable_expose: bool = True, timeout: float = 10.0) -> tuple[bool, str]:
    """Stop the tracked llama-server process (releasing any sleep inhibitor) and optionally disable Tailscale serve."""
    state = load_state()
    if state is None:
        return False, "Nessun server tracciato da llmctl."

    msgs: list[str] = []
    if state.pid and is_pid_llama_server(state.pid):
        leaf_pid = find_llama_server_pid(state.pid) or state.pid
        try:
            os.kill(leaf_pid, signal.SIGTERM)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if not is_pid_llama_server(state.pid):
                    break
                time.sleep(0.2)
            if is_pid_llama_server(state.pid):
                try:
                    os.killpg(os.getpgid(state.pid), signal.SIGKILL)
                except OSError:
                    os.kill(leaf_pid, signal.SIGKILL)
                msgs.append(f"Processo PID {leaf_pid} terminato forzatamente (SIGKILL).")
            else:
                msgs.append(f"llama-server (PID {leaf_pid}) arrestato.")
            if sleep_inhibit_active(state.sleep_inhibit):
                msgs.append("Blocco sospensione PC rilasciato.")
        except ProcessLookupError:
            msgs.append("Il processo era già terminato.")
        except PermissionError as exc:
            return False, f"Permesso negato per terminare PID {leaf_pid}: {exc}"
    else:
        msgs.append("Nessun processo llama-server attivo (stato ripulito).")

    if disable_expose and state.expose == "tailscale":
        ok, ts_msg = disable_tailscale_serve(https_port=state.tailscale_https_port)
        if ok:
            msgs.append(ts_msg)

    clear_state()
    return True, " ".join(msgs)
