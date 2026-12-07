"""Real-time Rich Live dashboard (GPU, live tok/s, MTP rate, slots, and logs)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llmctl.config import LOG_FILE, RuntimeState
from llmctl.gpu import GpuInfo, query_gpu
from llmctl.server import (
    api_metrics,
    api_slots,
    find_llama_server_pid,
    is_pid_llama_server,
    sleep_inhibit_active,
    tail_log,
)

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def render_sparkline(values: list[float], width: int = 28) -> str:
    if not values:
        return "─" * width
    tail = values[-width:]
    hi = max(tail)
    if hi <= 0.01:
        return "▁" * len(tail)
    out = []
    for v in tail:
        idx = int(round((max(0.0, v) / hi) * (len(_SPARK_CHARS) - 1)))
        out.append(_SPARK_CHARS[min(len(_SPARK_CHARS) - 1, max(0, idx))])
    return "".join(out)


@dataclass
class LiveThroughputTracker:
    """Computes live mid-generation tok/s from /slots and /metrics deltas."""

    history: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    _prev_time: float | None = None
    _prev_slot_task: int | None = None
    _prev_slot_decoded: int = 0
    _prev_slot_prompt: int = 0
    _prev_metric_predicted: float = 0.0
    _prev_metric_prompt: float = 0.0
    live_gen_tps: float = 0.0
    live_prompt_tps: float = 0.0
    peak_gen_tps: float = 0.0
    is_generating: bool = False
    is_prefilling: bool = False
    active_decoded: int = 0
    active_prompt_tokens: int = 0
    active_prompt_total: int = 0
    active_ctx_max: int = 0
    active_slot_count: int = 0
    busy_slot_count: int = 0
    deferred_requests: int = 0

    def update(self, slots: Any, metrics: dict[str, float], now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        dt = (t - self._prev_time) if self._prev_time is not None else 0.0

        # Inspect /slots for instantaneous mid-generation and mid-prefill counts
        busy = 0
        slot_decoded = 0
        slot_prompt_proc = 0
        slot_prompt_total = 0
        slot_ctx = 0
        slot_task: int | None = None

        if isinstance(slots, list):
            self.active_slot_count = len(slots)
            for s in slots:
                if not isinstance(s, dict):
                    continue
                slot_ctx = max(slot_ctx, int(s.get("n_ctx") or 0))
                if s.get("is_processing"):
                    busy += 1
                    slot_task = s.get("id_task")
                    slot_prompt_proc += int(s.get("n_prompt_tokens_processed") or 0)
                    slot_prompt_total += int(s.get("n_prompt_tokens") or 0)
                    nt = s.get("next_token")
                    if isinstance(nt, list) and nt and isinstance(nt[0], dict):
                        slot_decoded += int(nt[0].get("n_decoded") or 0)
        self.busy_slot_count = busy
        self.deferred_requests = int(metrics.get("llamacpp:requests_deferred", 0.0))
        self.is_generating = busy > 0 or (metrics.get("llamacpp:requests_processing", 0.0) > 0)
        self.is_prefilling = busy > 0 and slot_decoded == 0 and slot_prompt_total > 0
        self.active_decoded = slot_decoded
        self.active_prompt_tokens = slot_prompt_proc or slot_prompt_total
        self.active_prompt_total = slot_prompt_total
        self.active_ctx_max = slot_ctx

        pred_total = metrics.get("llamacpp:tokens_predicted_total", 0.0)
        prompt_total = metrics.get("llamacpp:prompt_tokens_total", 0.0)

        inst_gen = 0.0
        inst_prompt = 0.0
        if dt > 0.05:
            # Prefer mid-request /slots delta when actively generating on same task.
            # Only fall back to /metrics predicted counter if previous tick already recorded it
            # (avoids bogus spikes when attaching mid-session or when a batch finishes).
            if busy > 0 and slot_task == self._prev_slot_task and slot_decoded > self._prev_slot_decoded:
                inst_gen = (slot_decoded - self._prev_slot_decoded) / dt
            elif busy > 0 and self._prev_metric_predicted > 0 and pred_total > self._prev_metric_predicted:
                inst_gen = (pred_total - self._prev_metric_predicted) / dt

            if busy > 0 and slot_task == self._prev_slot_task and slot_prompt_proc > self._prev_slot_prompt:
                inst_prompt = (slot_prompt_proc - self._prev_slot_prompt) / dt
            elif busy > 0 and self._prev_metric_prompt > 0 and prompt_total > self._prev_metric_prompt:
                inst_prompt = (prompt_total - self._prev_metric_prompt) / dt

        # Smooth slightly while generating; decay quickly to 0 when idle
        if inst_gen > 0:
            self.live_gen_tps = inst_gen if self.live_gen_tps <= 0.1 else (0.65 * inst_gen + 0.35 * self.live_gen_tps)
            self.peak_gen_tps = max(self.peak_gen_tps, self.live_gen_tps)
        elif not self.is_generating or self.is_prefilling:
            self.live_gen_tps = 0.0

        if inst_prompt > 0:
            self.live_prompt_tps = (
                inst_prompt if self.live_prompt_tps <= 0.1 else (0.65 * inst_prompt + 0.35 * self.live_prompt_tps)
            )
        elif not self.is_prefilling:
            self.live_prompt_tps = 0.0

        self.history.append(self.live_gen_tps)
        self._prev_time = t
        self._prev_slot_task = slot_task if busy > 0 else None
        self._prev_slot_decoded = slot_decoded if busy > 0 else 0
        self._prev_slot_prompt = slot_prompt_proc if busy > 0 else 0
        self._prev_metric_predicted = pred_total
        self._prev_metric_prompt = prompt_total


def _vram_bar_compact(used_mib: int, total_mib: int, width: int = 20) -> str:
    if total_mib <= 0:
        return "N/A"
    ratio = min(1.0, max(0.0, used_mib / total_mib))
    filled = int(round(ratio * width))
    color = "green" if ratio < 0.75 else ("yellow" if ratio < 0.90 else "red")
    return f"[{color}]{'█' * filled}{'░' * (width - filled)}[/{color}] {used_mib / 1024:.1f}/{total_mib / 1024:.1f} GiB"


def _style_log_lines(raw_text: str) -> Text:
    out = Text()
    for idx, line in enumerate(raw_text.splitlines()):
        if idx > 0:
            out.append("\n")
        low = line.lower()
        if " e " in low or "error" in low or "failed" in low:
            style = "bold red"
        elif " w " in low or "warn" in low:
            style = "yellow"
        elif "eval time" in low or "tokens per second" in low or "tok/s" in low:
            style = "bold green"
        elif "prompt" in low or "slot " in low:
            style = "cyan"
        else:
            style = "dim white"
        out.append(line, style=style)
    return out


@dataclass
class RamInfo:
    total_mib: int
    used_mib: int
    available_mib: int
    server_rss_mib: int | None = None


def query_ram(pid: int | None = None) -> RamInfo | None:
    """Read system RAM usage from /proc/meminfo and optional process RSS from /proc/<pid>/status."""
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except (OSError, ValueError):
        return None

    if total_kb <= 0:
        return None

    total_mib = total_kb // 1024
    avail_mib = avail_kb // 1024
    used_mib = max(0, total_mib - avail_mib)

    rss_mib: int | None = None
    if pid and pid > 0:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss_mib = int(line.split()[1]) // 1024
                        break
        except (OSError, ValueError):
            pass

    return RamInfo(total_mib=total_mib, used_mib=used_mib, available_mib=avail_mib, server_rss_mib=rss_mib)


def build_watch_renderable(
    state: RuntimeState,
    gpu: GpuInfo | None,
    metrics: dict[str, float],
    tracker: LiveThroughputTracker,
    log_text: str,
    alive: bool,
    ram: RamInfo | None = None,
) -> Group:
    # Top status bar
    status_badge = "[bold green]ONLINE[/bold green]" if alive else "[bold red]OFFLINE[/bold red]"
    if tracker.is_prefilling:
        gen_badge = "[bold black on cyan] PREFILLING [/bold black on cyan]"
    elif tracker.is_generating:
        gen_badge = "[bold black on green] GENERATING [/bold black on green]"
    else:
        gen_badge = "[dim] IDLE [/dim]"
    endpoint = state.tailscale_url or f"http://{state.host}:{state.port}"

    header = Text.from_markup(
        f" {status_badge}  {gen_badge}  "
        f"[bold cyan]{state.model_id or state.mode.upper()}[/bold cyan]  "
        f"[dim]|[/dim] {endpoint}  [dim]| Ctrl+C per uscire[/dim]"
    )

    # Metrics & GPU grid
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)

    # Left panel: Throughput & Tokens
    tot_gen_f = metrics.get("llamacpp:tokens_predicted_total", 0.0)
    tot_gen_sec = metrics.get("llamacpp:tokens_predicted_seconds_total", 0.0)
    tot_prompt_f = metrics.get("llamacpp:prompt_tokens_total", 0.0)
    tot_prompt_sec = metrics.get("llamacpp:prompt_seconds_total", 0.0)

    avg_gen = metrics.get("llamacpp:predicted_tokens_seconds", 0.0)
    if avg_gen <= 0.0 and tot_gen_sec > 0.0:
        avg_gen = tot_gen_f / tot_gen_sec

    avg_prompt = metrics.get("llamacpp:prompt_tokens_seconds", 0.0)
    if avg_prompt <= 0.0 and tot_prompt_sec > 0.0:
        avg_prompt = tot_prompt_f / tot_prompt_sec

    tot_gen = int(tot_gen_f)
    tot_prompt = int(tot_prompt_f)
    tot_cached = int(metrics.get("llamacpp:prompt_tokens_cached_total", 0.0))
    draft_tot = metrics.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
    draft_acc = metrics.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
    mtp_pct = (draft_acc / draft_tot * 100.0) if draft_tot > 0 else None

    spark = render_sparkline(list(tracker.history), width=26)
    live_color = "bold green" if tracker.live_gen_tps > 0 else "dim"
    prompt_display = tracker.live_prompt_tps if tracker.live_prompt_tps > 0 else avg_prompt
    prompt_tag = "live" if tracker.live_prompt_tps > 0 else "media"

    tp_lines = [
        f"[bold]Live Gen:[/bold]    [{live_color}]{tracker.live_gen_tps:6.1f} tok/s[/{live_color}]  [green]{spark}[/green]",
        f"[bold]Media Gen:[/bold]   [cyan]{avg_gen:6.1f} tok/s[/cyan]   [dim]Picco: {tracker.peak_gen_tps:.1f} tok/s[/dim]",
        f"[bold]Prompt:[/bold]      [cyan]{prompt_display:6.1f} tok/s[/cyan] [dim]({prompt_tag})  Cache: {tot_cached:,}[/dim]",
        f"[bold]Totale Tok:[/bold]  Gen [bold]{tot_gen:,}[/bold]  |  Prompt [bold]{tot_prompt:,}[/bold]",
    ]
    if mtp_pct is not None:
        tp_lines.append(f"[bold]MTP Accept:[/bold]  [bold green]{mtp_pct:5.1f}%[/bold green] [dim]({int(draft_acc):,}/{int(draft_tot):,} draft)[/dim]")
    else:
        tp_lines.append("[bold]MTP Accept:[/bold]  [dim]in attesa di richieste...[/dim]")

    queue_badge = f"  [bold yellow]Coda: {tracker.deferred_requests}[/bold yellow]" if tracker.deferred_requests > 0 else ""
    if tracker.is_prefilling:
        tp_lines.append(
            f"[bold]Slot Attivi:[/bold] [bold cyan]{tracker.busy_slot_count}/{max(1, tracker.active_slot_count)}[/bold cyan] "
            f"[dim](prefill {tracker.active_prompt_tokens:,}/{tracker.active_prompt_total:,} tok)[/dim]{queue_badge}"
        )
    elif tracker.is_generating:
        tp_lines.append(
            f"[bold]Slot Attivi:[/bold] [bold green]{tracker.busy_slot_count}/{max(1, tracker.active_slot_count)}[/bold green] "
            f"[dim](+{tracker.active_decoded} tok, ctx {tracker.active_prompt_tokens + tracker.active_decoded:,}/{tracker.active_ctx_max:,})[/dim]{queue_badge}"
        )
    else:
        tp_lines.append(f"[bold]Slot Attivi:[/bold] 0/{max(1, tracker.active_slot_count)} [dim](pronto)[/dim]{queue_badge}")

    tp_panel = Panel("\n".join(tp_lines), title="[bold cyan]Throughput & Token Real-Time[/bold cyan]", box=box.ROUNDED)

    # Right panel: RTX 4090 & System RAM Telemetry
    if gpu is not None:
        util_color = "bold green" if gpu.utilization_pct >= 50 else "cyan"
        gpu_lines = [
            f"[bold]{gpu.name}[/bold]",
            f"[bold]VRAM:[/bold]   {_vram_bar_compact(gpu.used_mib, gpu.total_mib)}",
            f"[bold]Libera:[/bold] [bold]{gpu.free_gib:.1f} GiB[/bold]   [bold]GPU Util:[/bold] [{util_color}]{gpu.utilization_pct}%[/{util_color}]",
            f"[bold]Temp:[/bold]   {gpu.temperature_c}°C       [bold]Power:[/bold]    {gpu.power_draw_w:.0f} / {gpu.power_limit_w:.0f} W",
        ]
    else:
        gpu_lines = ["[yellow]Telemetria nvidia-smi non disponibile.[/yellow]"]

    if ram is not None:
        rss_note = f" [dim](srv: {ram.server_rss_mib / 1024:.1f} GiB)[/dim]" if ram.server_rss_mib is not None else ""
        gpu_lines.append(f"[bold]RAM:[/bold]    {_vram_bar_compact(ram.used_mib, ram.total_mib)}{rss_note}")

    inhibit_badge = (
        f"[green]{state.sleep_inhibit}[/green]"
        if sleep_inhibit_active(state.sleep_inhibit)
        else f"[yellow]{state.sleep_inhibit or 'off'}[/yellow]"
    )
    gpu_lines.append(
        f"[bold]Mode:[/bold]   {state.mode.upper()}   [bold]Expose:[/bold] [green]{state.expose}[/green]   [bold]No-Sleep:[/bold] {inhibit_badge}"
    )

    gpu_panel = Panel("\n".join(gpu_lines), title="[bold magenta]RTX 4090 & RAM Live[/bold magenta]", box=box.ROUNDED)

    grid.add_row(tp_panel, gpu_panel)

    # Bottom panel: Real-time logs
    styled_logs = _style_log_lines(log_text) if log_text else Text("(nessun log disponibile)", style="dim")
    log_panel = Panel(
        styled_logs,
        title=f"[bold]Log Real-Time[/bold] [dim]({state.log_file})[/dim]",
        box=box.ROUNDED,
        border_style="blue",
    )

    return Group(header, grid, log_panel)


def run_watch_dashboard(
    console: Console,
    state: RuntimeState,
    *,
    interval: float = 0.4,
    log_lines: int = 16,
    max_ticks: int | None = None,
) -> None:
    """Run an interactive Rich Live monitor until Ctrl+C (or max_ticks for testing)."""
    tracker = LiveThroughputTracker()
    log_path = Path(state.log_file or LOG_FILE)
    ticks = 0

    def _snapshot() -> Group:
        alive = is_pid_llama_server(state.pid)
        gpu = query_gpu()
        srv_pid = find_llama_server_pid(state.pid) if alive else None
        ram = query_ram(srv_pid or (state.pid if alive else None))
        _, metrics = api_metrics(state.port, api_key=state.api_key) if alive else (0, {})
        _, slots = api_slots(state.port, api_key=state.api_key) if alive else (0, [])
        tracker.update(slots, metrics)
        logs = tail_log(log_path, lines=log_lines)
        return build_watch_renderable(state, gpu, metrics, tracker, logs, alive, ram=ram)

    use_alt_screen = max_ticks is None
    with Live(
        _snapshot(),
        console=console,
        refresh_per_second=max(1, int(round(1.0 / max(0.1, interval)))),
        screen=use_alt_screen,
    ) as live:
        try:
            while True:
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    break
                time.sleep(interval)
                live.update(_snapshot())
        except KeyboardInterrupt:
            pass
