"""llmctl — Interactive CLI for llama.cpp on RTX 4090 with Tailscale exposure."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.syntax import Syntax
from rich.table import Table

from llmctl import __version__
from llmctl.config import (
    CONFIG_FILE,
    LOG_FILE,
    PRESETS_FILE,
    AppConfig,
    RuntimeState,
    load_benchmarks,
    load_config,
    load_state,
    save_benchmark,
    save_config,
    save_state,
)
from llmctl.gguf import ModelInfo, discover_models, resolve_model
from llmctl.gpu import GpuInfo, RuntimePlan, effective_gpu_for_planning, plan_model_runtime, query_gpu
from llmctl.monitor import run_watch_dashboard
from llmctl.presets import (
    build_router_cmd,
    build_single_model_cmd,
    render_presets_ini,
    write_presets_ini,
)
from llmctl.server import (
    SLEEP_INHIBIT_DENIED,
    api_health,
    api_load_model,
    api_models,
    api_slots,
    api_test_chat,
    api_unload_all,
    api_unload_model,
    find_llama_server_pid,
    sleep_inhibit_active,
    get_running_state,
    start_background,
    start_foreground,
    stop_server,
    tail_log,
)
from llmctl.service import render_systemd_unit
from llmctl.tailscale import (
    TailscaleStatus,
    disable_tailscale_serve,
    enable_tailscale_serve,
    firewalld_hint_for_tailscale,
    get_lan_ip,
    get_tailscale_serve_status,
    get_tailscale_status,
    resolve_bind_host,
)

app = typer.Typer(
    name="llmctl",
    help="Gestisci llama.cpp su RTX 4090 con pianificazione VRAM dinamica ed esposizione Tailscale.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _fit_badge(fit: str) -> str:
    if fit == "full_vram":
        return "[bold green]FULL VRAM[/bold green]"
    if fit == "tight_vram":
        return "[bold yellow]TIGHT VRAM[/bold yellow]"
    return "[bold magenta]HYBRID GPU+CPU[/bold magenta]"


def _vram_bar(used_mib: int, total_mib: int, width: int = 24) -> str:
    if total_mib <= 0:
        return "[dim]N/A[/dim]"
    ratio = min(1.0, max(0.0, used_mib / total_mib))
    filled = int(round(ratio * width))
    color = "green" if ratio < 0.75 else ("yellow" if ratio < 0.90 else "red")
    bar = "█" * filled + "░" * (width - filled)
    return f"[{color}]{bar}[/{color}] {used_mib / 1024:.1f}/{total_mib / 1024:.1f} GiB ({ratio * 100:.0f}%)"


def _print_gpu_banner(gpu: GpuInfo | None) -> None:
    if gpu is None:
        console.print("[yellow]GPU NVIDIA non rilevata via nvidia-smi.[/yellow]")
        return
    pm = "[green]ON[/green]" if gpu.persistence_mode else "[yellow]OFF[/yellow]"
    console.print(
        f"[bold cyan]{gpu.name}[/bold cyan]  "
        f"VRAM: {_vram_bar(gpu.used_mib, gpu.total_mib)}  "
        f"Libera: [bold]{gpu.free_gib:.1f} GiB[/bold]  "
        f"Temp: {gpu.temperature_c}°C  "
        f"Power: {gpu.power_draw_w:.0f}/{gpu.power_limit_w:.0f}W  "
        f"Persist: {pm}"
    )


def _print_connection_card(state: RuntimeState, ts: TailscaleStatus | None = None) -> None:
    ts = ts or get_tailscale_status()
    local_base = f"http://127.0.0.1:{state.port}"

    lines: list[str] = []
    lines.append(f"[bold]Modalità:[/bold]      {state.mode.upper()}  (PID {state.pid or '-'})")
    if state.model_id:
        lines.append(f"[bold]Modello:[/bold]       [cyan]{state.model_id}[/cyan]")
    lines.append(f"[bold]Esposizione:[/bold]   [bold green]{state.expose}[/bold green]  (bind: {state.host}:{state.port})")
    if sleep_inhibit_active(state.sleep_inhibit):
        lines.append(f"[bold]Sospensione:[/bold]   [bold green]BLOCCATA[/bold green] ({state.sleep_inhibit} — ripristinata allo stop)")
    elif state.sleep_inhibit == SLEEP_INHIBIT_DENIED:
        lines.append(
            "[bold]Sospensione:[/bold]   [yellow]Non inibita[/yellow] "
            "[dim](polkit ha negato systemd-inhibit, tipico da SSH: serve una regola polkit per "
            "org.freedesktop.login1.inhibit-block-sleep/-idle)[/dim]"
        )
    else:
        lines.append("[bold]Sospensione:[/bold]   [yellow]Non inibita[/yellow]")
    lines.append(f"[bold]API Locale:[/bold]    {local_base}/v1")
    lines.append(f"[bold]Web UI:[/bold]        {local_base}")

    primary_url = local_base
    if state.expose == "tailscale" and state.tailscale_url:
        primary_url = state.tailscale_url
        lines.append(f"[bold]Tailscale HTTPS:[/bold] [bold cyan]{state.tailscale_url}/v1[/bold cyan]")
        lines.append(f"[bold]Web UI Remota:[/bold]   [cyan]{state.tailscale_url}[/cyan]")
    elif state.expose == "tailscale-bind" and ts.ipv4:
        primary_url = f"http://{ts.ipv4}:{state.port}"
        lines.append(f"[bold]Tailscale IP:[/bold]  [bold cyan]{primary_url}/v1[/bold cyan]")
        if ts.dns_name:
            lines.append(f"[bold]MagicDNS:[/bold]      [cyan]http://{ts.dns_name}:{state.port}/v1[/cyan]")
    elif state.expose == "lan":
        lan_ip = get_lan_ip()
        if lan_ip:
            primary_url = f"http://{lan_ip}:{state.port}"
            lines.append(f"[bold]LAN URL:[/bold]       [bold cyan]{primary_url}/v1[/bold cyan]")
        if ts.running and ts.ipv4:
            lines.append(f"[bold]Tailscale IP:[/bold]  [cyan]http://{ts.ipv4}:{state.port}/v1[/cyan]")

    if state.api_key:
        lines.append(f"[bold]API Key:[/bold]       [yellow]{state.api_key}[/yellow]")

    auth_hdr = f'-H "Authorization: Bearer {state.api_key}" ' if state.api_key else ""
    lines.append("")
    lines.append("[dim]Test rapido da client remoto:[/dim]")
    lines.append(f"  curl {auth_hdr}{primary_url}/v1/models")

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold green]Server LLM Attivo[/bold green]",
            border_style="green",
            expand=False,
        )
    )

    if state.expose == "tailscale-bind":
        console.print(
            "[dim]Se i client Tailscale non raggiungono la porta, assicurati che firewalld consenta tailscale0:[/dim]"
        )
        for cmd in firewalld_hint_for_tailscale(state.port):
            console.print(f"  [dim]{cmd}[/dim]")


def _fallback_from_tailscale_serve() -> str:
    """Tailnet without HTTPS certs: `tailscale serve` would hang waiting for admin approval.

    Offer tailscale-bind (plain HTTP on the 100.x IP, still tailnet-only) instead.
    Interactive sessions get a prompt; non-interactive ones switch automatically.
    """
    console.print(
        "[bold yellow]HTTPS non è abilitato sul tailnet:[/bold yellow] `tailscale serve` non può pubblicare il server.\n"
        "[dim]Per usare la modalità `tailscale` abilita MagicDNS + HTTPS Certificates su "
        "https://login.tailscale.com/admin/dns[/dim]"
    )
    if sys.stdin.isatty() and not Confirm.ask(
        "Usare [cyan]tailscale-bind[/cyan] (HTTP sull'IP 100.x, visibile solo nel tailnet)?",
        default=True,
    ):
        console.print("[yellow]Il server verrà avviato solo in locale (127.0.0.1).[/yellow]")
        return "local"
    console.print("[cyan]Esposizione impostata su tailscale-bind.[/cyan]")
    return "tailscale-bind"


def _ensure_binary(path: Path, name: str) -> None:
    if not path.is_file():
        console.print(f"[bold red]Errore:[/bold red] {name} non trovato in [cyan]{path}[/cyan].")
        console.print("Esegui `llmctl update` o verifica `llama_cpp_dir` con `llmctl config --show`.")
        raise typer.Exit(code=1)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llmctl [bold]{__version__}[/bold]")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None, "--version", "-V", callback=_version_callback, is_eager=True, help="Mostra la versione di llmctl."
    ),
) -> None:
    """CLI ad alte prestazioni per gestire llama.cpp su RTX 4090 e Tailscale."""


@app.command()
def models(
    kv: Optional[str] = typer.Option(None, "--kv", help="Tipo KV cache (auto, q8_0, q4_0, f16)."),
    mtp: Optional[bool] = typer.Option(None, "--mtp/--no-mtp", help="Considera MTP speculative decoding."),
    vision: Optional[bool] = typer.Option(None, "--vision/--no-vision", help="Considera proiettore Vision (mmproj) se presente."),
    as_json: bool = typer.Option(False, "--json", help="Output in formato JSON."),
) -> None:
    """Scansiona la cartella modelli, ispeziona i GGUF e stima il fit in VRAM."""
    cfg = load_config()
    gpu = query_gpu()
    running = get_running_state()
    plan_gpu = effective_gpu_for_planning(gpu, find_llama_server_pid(running.pid) if running else None)
    found = discover_models(cfg.models_path)

    if not found:
        console.print(f"[yellow]Nessun file .gguf trovato in {cfg.models_path}[/yellow]")
        raise typer.Exit(code=1)

    kv_type = kv or cfg.kv_cache_type
    use_mtp = cfg.enable_mtp if mtp is None else mtp
    use_vis = cfg.enable_vision if vision is None else vision

    plans = [
        plan_model_runtime(
            m,
            plan_gpu,
            kv_type=kv_type,
            enable_mtp=use_mtp,
            enable_vision=use_vis,
            safety_margin_mib=cfg.vram_safety_margin_mib,
            cpu_threads=cfg.cpu_threads,
        )
        for m in found
    ]

    benchmarks = load_benchmarks()

    if as_json:
        out = []
        for p in plans:
            meas = benchmarks.get(p.model.model_id)
            out.append(
                {
                    "model_id": p.model.model_id,
                    "path": str(p.model.path),
                    "size_gib": round(p.model.size_gib, 2),
                    "vram_weights_gib": round(p.model.vram_weights_gib, 2),
                    "lazy_ssd_gib": round(p.model.lazy_size_gib, 2),
                    "architecture": p.model.architecture,
                    "is_moe": p.model.is_moe,
                    "has_ple": p.model.has_ple,
                    "quantization": p.model.quantization,
                    "layers": p.model.block_count,
                    "max_ctx": p.model.context_length,
                    "has_mtp": p.model.has_mtp,
                    "fit": p.fit,
                    "recommended_ctx": p.ctx_size,
                    "ngl": p.ngl,
                    "use_mtp": p.use_mtp,
                    "est_vram_gib": round(p.est_total_vram_mib / 1024.0, 2),
                    "est_tps": p.est_tps,
                    "measured_tps": meas.get("gen_tps") if meas else None,
                }
            )
        console.print_json(json.dumps(out))
        return

    _print_gpu_banner(gpu)
    table = Table(
        title=f"Modelli in {cfg.models_path}  (KV: {kv_type})",
        box=box.ROUNDED,
        show_lines=False,
    )
    table.add_column("#", style="dim", justify="right", width=2)
    table.add_column("Model ID", style="bold cyan", min_width=24, overflow="fold")
    table.add_column("Peso", justify="right")
    table.add_column("Arch", justify="center")
    table.add_column("Quant", justify="center")
    table.add_column("MTP", justify="center")
    table.add_column("Fit 4090", justify="center")
    table.add_column("Ctx (KV)", justify="right")
    table.add_column("VRAM", justify="right")
    table.add_column("Tok/s", justify="right")

    for idx, plan in enumerate(plans, start=1):
        m = plan.model
        mtp_badge = "[bold green]SÌ[/bold green]" if m.has_mtp else "[dim]-[/dim]"
        tags: list[str] = []
        if m.block_count:
            tags.append(f"{m.block_count}L")
        if m.is_moe:
            tags.append("MoE")
        if m.has_ple:
            tags.append("SSD")
        if plan.use_vision:
            tags.append("Vis-CPU" if plan.vision_on_cpu else "Vis")
        arch_str = f"{m.architecture} ({','.join(tags)})" if tags else m.architecture
        peso_str = (
            f"{m.vram_weights_gib:.1f}G+{m.lazy_size_gib:.1f}G"
            if m.has_ple and m.lazy_tensor_bytes > 0
            else f"{m.size_gib:.1f} GiB"
        )
        meas = benchmarks.get(m.model_id)
        if meas and meas.get("gen_tps"):
            tps_str = f"[bold green]{meas['gen_tps']:.0f} t/s ★[/bold green]"
        else:
            tps_color = "green" if plan.est_tps >= 80 else ("cyan" if plan.est_tps >= 35 else "yellow")
            tps_str = f"[{tps_color}]~{plan.est_tps:.0f} t/s[/{tps_color}]"
        table.add_row(
            str(idx),
            m.model_id,
            peso_str,
            arch_str,
            m.quantization,
            mtp_badge,
            _fit_badge(plan.fit),
            f"{plan.ctx_size:,} ({plan.kv_type})",
            f"{plan.est_total_vram_mib / 1024:.1f} GiB",
            tps_str,
        )

    console.print(table)
    if plan_gpu is not gpu and plan_gpu is not None:
        console.print(
            f"[dim]Stime calcolate con {plan_gpu.free_gib:.1f} GiB liberi (includendo la VRAM liberabile dal llama-server attivo).[/dim]"
        )
    console.print("[dim]Tok/s: ~stima da banda GPU/RAM e parametri attivi; ★ = velocità reale misurata con `llmctl test`.[/dim]")


@app.command()
def start(
    model: Optional[str] = typer.Argument(None, help="Model ID, sottostringa (es. q4, q5, q8) o percorso .gguf."),
    router: bool = typer.Option(False, "--router", "-r", help="Avvia in Router Mode (tutti i modelli, hot-swap automatico)."),
    expose: Optional[str] = typer.Option(
        None,
        "--expose",
        "-e",
        help="Modalità rete: local | tailscale (HTTPS serve) | tailscale-bind (IP 100.x) | lan (0.0.0.0).",
    ),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Porta locale llama-server (default: 8080)."),
    ts_port: Optional[int] = typer.Option(None, "--ts-port", help="Porta HTTPS di tailscale serve (default: 443)."),
    ctx: Optional[int] = typer.Option(None, "--ctx", "-c", help="Override dimensione contesto (es. 98304, 131072)."),
    kv: Optional[str] = typer.Option(None, "--kv", help="Quantizzazione KV cache (auto, q8_0, q4_0, f16)."),
    cache_ram: Optional[int] = typer.Option(None, "--cache-ram", help="RAM in MiB per prompt cache multi-agente (default: auto da RAM sistema)."),
    mtp: Optional[bool] = typer.Option(None, "--mtp/--no-mtp", help="Abilita/disabilita speculative decoding MTP."),
    vision: Optional[bool] = typer.Option(None, "--vision/--no-vision", help="Abilita/disabilita Vision (mmproj) se disponibile (default: ON)."),
    think_budget: Optional[int] = typer.Option(
        None,
        "--think-budget",
        help="Budget max token per <think> (default: 4096; -1 = illimitato, 0 = disabilitato).",
    ),
    preserve_reasoning: Optional[bool] = typer.Option(
        None,
        "--preserve-reasoning/--no-preserve-reasoning",
        help="Mantieni i blocchi <think> storici nel contesto (default: OFF per non gonfiare la chat).",
    ),
    parallel: Optional[int] = typer.Option(None, "--parallel", "-np", help="Numero di slot paralleli (default: 1)."),
    idle: Optional[int] = typer.Option(None, "--idle", help="Secondi di inattività prima di scaricare la VRAM (0 = disabilitato)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key Bearer (vuota = nessuna auth)."),
    exclude_hybrid: bool = typer.Option(False, "--exclude-hybrid", help="In Router Mode, esclude modelli che non entrano in VRAM."),
    replace: bool = typer.Option(False, "--replace", help="Se un server è già attivo, lo riavvia."),
    inhibit: Optional[bool] = typer.Option(None, "--inhibit/--no-inhibit", help="Impedisci la sospensione del PC finché il server è attivo (default: ON)."),
    watch: bool = typer.Option(False, "--watch", "-w", help="Apri subito la dashboard live (tok/s + GPU + log) dopo l'avvio."),
    fg: bool = typer.Option(False, "--fg", help="Esegui in foreground mostrando i log in diretta."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Mostra il comando e presets.ini senza avviare il server."),
) -> None:
    """Avvia llama-server (interattivo, modello singolo o Router Mode) con ottimizzazioni RTX 4090."""
    cfg = load_config()
    _ensure_binary(cfg.llama_server_bin, "llama-server")

    running = get_running_state()
    if running and not dry_run:
        if not replace:
            console.print(
                f"[yellow]Un server è già attivo (PID {running.pid}, porta {running.port}, modalità {running.mode}).[/yellow]"
            )
            console.print("Usa `llmctl stop`, `llmctl expose ...`, oppure rilancia con `--replace`.")
            raise typer.Exit(code=1)
        ok, msg = stop_server(disable_expose=True)
        console.print(f"[dim]{msg}[/dim]")

    gpu = query_gpu()
    plan_gpu = (
        effective_gpu_for_planning(gpu, find_llama_server_pid(running.pid))
        if (dry_run and running is not None)
        else gpu
    )
    found = discover_models(cfg.models_path)
    if not found and (router or not model or not Path(model).expanduser().is_file()):
        console.print(f"[bold red]Nessun modello .gguf trovato in {cfg.models_path}[/bold red]")
        raise typer.Exit(code=1)

    kv_type = kv or cfg.kv_cache_type
    use_mtp = cfg.enable_mtp if mtp is None else mtp
    use_vis = cfg.enable_vision if vision is None else vision
    effective_think = cfg.reasoning_budget if think_budget is None else think_budget
    effective_preserve = cfg.preserve_reasoning if preserve_reasoning is None else preserve_reasoning
    listen_port = port if port is not None else cfg.port
    https_port = ts_port if ts_port is not None else cfg.tailscale_https_port
    effective_key = cfg.api_key if api_key is None else api_key
    effective_idle = cfg.idle_unload_seconds if idle is None else idle
    effective_parallel = parallel if parallel is not None else cfg.parallel
    effective_cache_ram = cfg.cache_ram_mib if cache_ram is None else cache_ram
    effective_inhibit = cfg.prevent_sleep if inhibit is None else inhibit

    selected_model: ModelInfo | None = None
    interactive_used = False

    if not router and model is None:
        interactive_used = True
        _print_gpu_banner(gpu)
        console.print("")
        plans = [
            plan_model_runtime(
                m,
                plan_gpu,
                kv_type=kv_type,
                enable_mtp=use_mtp,
                enable_vision=use_vis,
                safety_margin_mib=cfg.vram_safety_margin_mib,
                cpu_threads=cfg.cpu_threads,
            )
            for m in found
        ]

        table = Table(title="Scegli cosa avviare", box=box.ROUNDED)
        table.add_column("#", style="bold yellow", justify="right")
        table.add_column("Modalità / Modello", style="bold cyan")
        table.add_column("Peso", justify="right")
        table.add_column("MTP", justify="center")
        table.add_column("Fit RTX 4090", justify="center")
        table.add_column("Ctx Auto (KV)", justify="right")
        table.add_column("Tok/s", justify="right")

        benchmarks = load_benchmarks()
        table.add_row(
            "0",
            "[bold green]Router Mode[/bold green] (tutti i modelli, hot-swap + auto-unload)",
            "-",
            "[green]Auto[/green]",
            "[green]Dinamico[/green]",
            "Per modello",
            "-",
        )
        for idx, p in enumerate(plans, start=1):
            meas = benchmarks.get(p.model.model_id)
            if meas and meas.get("gen_tps"):
                tps_str = f"[bold green]{meas['gen_tps']:.0f} t/s ★[/bold green]"
            else:
                tps_str = f"~{p.est_tps:.0f} t/s"
            table.add_row(
                str(idx),
                p.model.model_id,
                f"{p.model.size_gib:.1f} GiB",
                "[green]SÌ[/green]" if p.use_mtp else "[dim]-[/dim]",
                _fit_badge(p.fit),
                f"{p.ctx_size:,} ({p.kv_type})",
                tps_str,
            )
        console.print(table)

        choice = IntPrompt.ask(
            "Seleziona numero",
            choices=[str(i) for i in range(0, len(found) + 1)],
            default=0,
        )
        if choice == 0:
            router = True
        else:
            selected_model = found[choice - 1]

        if expose is None:
            expose = Prompt.ask(
                "Esposizione rete",
                choices=["local", "tailscale", "tailscale-bind", "lan"],
                default=cfg.default_expose,
            )

    expose_mode = (expose or cfg.default_expose).lower()
    ts = get_tailscale_status()
    if expose_mode == "tailscale" and ts.running and not ts.https_enabled:
        expose_mode = _fallback_from_tailscale_serve()
    bind_host, host_err = resolve_bind_host(expose_mode, ts=ts)
    if host_err:
        console.print(f"[bold red]Errore rete:[/bold red] {host_err}")
        raise typer.Exit(code=1)

    if router:
        ini_text, plans = render_presets_ini(
            found,
            cfg,
            plan_gpu,
            kv_type=kv_type,
            enable_mtp=use_mtp,
            enable_vision=use_vis,
            parallel=effective_parallel,
            cache_ram_mib=effective_cache_ram,
            reasoning_budget=effective_think,
            preserve_reasoning=effective_preserve,
            include_hybrid=not exclude_hybrid,
        )
        if not plans:
            console.print("[bold red]Nessun modello idoneo per generare presets.ini.[/bold red]")
            raise typer.Exit(code=1)

        if dry_run:
            console.print(Panel(Syntax(ini_text, "ini", theme="monokai"), title=f"presets.ini ({PRESETS_FILE})"))
            cmd = build_router_cmd(
                cfg,
                PRESETS_FILE,
                host=bind_host,
                port=listen_port,
                api_key=effective_key,
                idle_seconds=effective_idle,
            )
            console.print("[bold]Comando:[/bold]")
            console.print(shlex.join(cmd))
            return

        write_presets_ini(PRESETS_FILE, ini_text)
        cmd = build_router_cmd(
            cfg,
            PRESETS_FILE,
            host=bind_host,
            port=listen_port,
            api_key=effective_key,
            idle_seconds=effective_idle,
        )
        state = RuntimeState(
            mode="router",
            model_id=", ".join(p.model.model_id for p in plans),
            host=bind_host,
            port=listen_port,
            expose=expose_mode,
            tailscale_https_port=https_port,
            api_key=effective_key,
            presets_path=str(PRESETS_FILE),
            prevent_sleep=effective_inhibit,
        )
        console.print(f"[green]Generato presets.ini con {len(plans)} modelli in [cyan]{PRESETS_FILE}[/cyan][/green]")
    else:
        if selected_model is None:
            assert model is not None
            selected_model = resolve_model(model, found)
            if selected_model is None:
                console.print(f"[bold red]Modello non trovato o ambiguo:[/bold red] {model!r}")
                console.print("Modelli disponibili:")
                for m in found:
                    console.print(f"  - [cyan]{m.model_id}[/cyan]")
                raise typer.Exit(code=1)

        plan = plan_model_runtime(
            selected_model,
            plan_gpu,
            kv_type=kv_type,
            ctx_override=ctx,
            enable_mtp=use_mtp,
            enable_vision=use_vis,
            safety_margin_mib=cfg.vram_safety_margin_mib,
            cpu_threads=cfg.cpu_threads,
        )
        if not interactive_used:
            _print_gpu_banner(gpu)
        extras: list[str] = []
        if effective_think < 0:
            extras.append("think=[bold]∞[/bold]")
        elif effective_think == 0:
            extras.append("think=[bold]OFF[/bold]")
        else:
            extras.append(f"think=[bold]{effective_think}[/bold]")
        if plan.use_vision:
            extras.append("vision=[bold green]CPU[/bold green]" if plan.vision_on_cpu else "vision=[bold green]GPU[/bold green]")
        if plan.use_lazy_ssd:
            extras.append("lazy-ssd=[bold green]ON[/bold green]")
        if plan.moe_cache_mib > 0:
            extras.append(f"moe-cache=[bold]{plan.moe_cache_mib}MiB[/bold]")
        extra_str = ("  " + "  ".join(extras)) if extras else ""
        console.print(
            f"[bold]Piano:[/bold] [cyan]{plan.model.model_id}[/cyan]  "
            f"{_fit_badge(plan.fit)}  "
            f"ngl=[bold]{plan.ngl}[/bold]  ctx=[bold]{plan.ctx_size:,}[/bold]  "
            f"kv=[bold]{plan.kv_type}[/bold]  cache-ram=[bold]{effective_cache_ram // 1024}GiB[/bold]  "
            f"mtp=[bold]{'ON' if plan.use_mtp else 'OFF'}[/bold]{extra_str}"
        )
        for note in plan.notes:
            console.print(f"  [dim]• {note}[/dim]")

        cmd = build_single_model_cmd(
            cfg,
            plan,
            host=bind_host,
            port=listen_port,
            api_key=effective_key,
            parallel=effective_parallel,
            idle_seconds=effective_idle,
            cache_ram_mib=effective_cache_ram,
            reasoning_budget=effective_think,
            preserve_reasoning=effective_preserve,
        )
        if dry_run:
            console.print("\n[bold]Comando:[/bold]")
            console.print(shlex.join(cmd))
            return

        state = RuntimeState(
            mode="single",
            model_id=plan.model.model_id,
            model_path=str(plan.model.path),
            host=bind_host,
            port=listen_port,
            expose=expose_mode,
            tailscale_https_port=https_port,
            api_key=effective_key,
            prevent_sleep=effective_inhibit,
        )

    # Activate tailscale serve if requested
    if expose_mode == "tailscale":
        ok_ts, res_ts = enable_tailscale_serve(listen_port, https_port=https_port)
        if ok_ts:
            state.tailscale_url = res_ts
        else:
            console.print(f"[bold yellow]Avviso Tailscale serve fallito:[/bold yellow]\n{res_ts}")
            console.print("[yellow]Il server verrà comunque avviato in locale (127.0.0.1).[/yellow]")
            state.expose = "local"

    if fg:
        _print_connection_card(state, ts=ts)
        console.print("[dim]Modalità foreground attiva — premi Ctrl+C per arrestare.[/dim]\n")
        rc = start_foreground(cmd, state)
        raise typer.Exit(code=rc)

    with console.status("[bold cyan]Avvio llama-server e caricamento sulla RTX 4090...[/bold cyan]"):
        ok, msg = start_background(cmd, state)

    if not ok:
        if state.expose == "tailscale":
            disable_tailscale_serve(https_port=https_port)
        console.print(f"[bold red]{msg}[/bold red]")
        recent = tail_log(lines=35)
        if recent:
            console.print(Panel(recent, title="Ultime righe di log", border_style="red"))
        raise typer.Exit(code=1)

    console.print(f"[green]{msg}[/green]")
    _print_connection_card(state, ts=ts)
    if watch:
        run_watch_dashboard(console, state)


@app.command()
def stop(
    keep_expose: bool = typer.Option(False, "--keep-expose", help="Non disattivare `tailscale serve` all'arresto."),
) -> None:
    """Arresta llama-server e libera completamente la VRAM."""
    ok, msg = stop_server(disable_expose=not keep_expose)
    if ok:
        console.print(f"[green]{msg}[/green]")
    else:
        console.print(f"[yellow]{msg}[/yellow]")


@app.command()
def restart() -> None:
    """Riavvia il server con gli ultimi parametri usati."""
    prev = load_state()
    if prev is None or not prev.command:
        console.print("[yellow]Nessuna sessione precedente trovata. Usa `llmctl start`.[/yellow]")
        raise typer.Exit(code=1)

    stop_server(disable_expose=False)

    new_state = RuntimeState(
        mode=prev.mode,
        model_id=prev.model_id,
        model_path=prev.model_path,
        host=prev.host,
        port=prev.port,
        expose=prev.expose,
        tailscale_https_port=prev.tailscale_https_port,
        tailscale_url=prev.tailscale_url,
        api_key=prev.api_key,
        presets_path=prev.presets_path,
        prevent_sleep=prev.prevent_sleep,
    )
    if new_state.expose == "tailscale":
        ok_ts, res_ts = enable_tailscale_serve(new_state.port, https_port=new_state.tailscale_https_port)
        if ok_ts:
            new_state.tailscale_url = res_ts

    with console.status("[bold cyan]Riavvio llama-server...[/bold cyan]"):
        ok, msg = start_background(prev.command, new_state)

    if not ok:
        console.print(f"[bold red]{msg}[/bold red]")
        console.print(Panel(tail_log(lines=30), title="Log", border_style="red"))
        raise typer.Exit(code=1)

    console.print(f"[green]{msg}[/green]")
    _print_connection_card(new_state)


@app.command()
def expose(
    mode: str = typer.Argument(
        ...,
        help="Modalità desiderata: tailscale (HTTPS serve) | tailscale-bind (IP 100.x) | lan (0.0.0.0) | off (solo locale).",
    ),
    ts_port: Optional[int] = typer.Option(None, "--ts-port", help="Porta HTTPS di tailscale serve (default: 443)."),
) -> None:
    """Attiva o disattiva al volo l'esposizione di rete (Tailscale / LAN / solo locale)."""
    mode_norm = mode.lower()
    if mode_norm == "local":
        mode_norm = "off"
    if mode_norm not in ("tailscale", "tailscale-bind", "lan", "off"):
        console.print("[bold red]Modalità non valida.[/bold red] Usa: tailscale, tailscale-bind, lan, off.")
        raise typer.Exit(code=1)

    state = get_running_state()
    cfg = load_config()
    https_port = ts_port if ts_port is not None else (state.tailscale_https_port if state else cfg.tailscale_https_port)

    if state is None:
        if mode_norm == "off":
            ok, msg = disable_tailscale_serve(https_port=https_port)
            console.print(f"[green]{msg}[/green]" if ok else f"[yellow]{msg}[/yellow]")
            return
        console.print("[yellow]Nessun server llama-server attivo.[/yellow] Avvialo direttamente con:")
        console.print(f"  [cyan]llmctl start --expose {mode_norm}[/cyan]")
        raise typer.Exit(code=1)

    ts = get_tailscale_status()

    # Fast path: live toggle tailscale serve without restarting llama-server when already on 127.0.0.1
    if mode_norm == "tailscale" and state.host == "127.0.0.1":
        ok_ts, res_ts = enable_tailscale_serve(state.port, https_port=https_port)
        if not ok_ts:
            console.print(f"[bold red]Errore Tailscale serve:[/bold red]\n{res_ts}")
            raise typer.Exit(code=1)
        state.expose = "tailscale"
        state.tailscale_https_port = https_port
        state.tailscale_url = res_ts
        save_state(state)
        console.print("[green]Esposizione Tailscale HTTPS attivata senza riavviare il modello![/green]")
        _print_connection_card(state, ts=ts)
        return

    if mode_norm == "off" and state.host == "127.0.0.1":
        if state.expose == "tailscale":
            ok_ts, msg_ts = disable_tailscale_serve(https_port=state.tailscale_https_port)
            console.print(f"[green]{msg_ts}[/green]" if ok_ts else f"[yellow]{msg_ts}[/yellow]")
        state.expose = "local"
        state.tailscale_url = None
        save_state(state)
        _print_connection_card(state, ts=ts)
        return

    # Changing bind host requires cleanly restarting llama-server with the new --host argument
    target_expose = "local" if mode_norm == "off" else mode_norm
    new_host, host_err = resolve_bind_host(target_expose, ts=ts)
    if host_err:
        console.print(f"[bold red]Errore rete:[/bold red] {host_err}")
        raise typer.Exit(code=1)

    new_cmd = list(state.command)
    if "--host" in new_cmd:
        idx = new_cmd.index("--host")
        if idx + 1 < len(new_cmd):
            new_cmd[idx + 1] = new_host
    else:
        new_cmd.extend(["--host", new_host])

    console.print(f"[cyan]Cambio bind host da {state.host} → {new_host} (riavvio rapido)...[/cyan]")
    stop_server(disable_expose=True)

    new_state = RuntimeState(
        mode=state.mode,
        model_id=state.model_id,
        model_path=state.model_path,
        host=new_host,
        port=state.port,
        expose=target_expose,
        tailscale_https_port=https_port,
        api_key=state.api_key,
        presets_path=state.presets_path,
        prevent_sleep=state.prevent_sleep,
    )
    if target_expose == "tailscale":
        ok_ts, res_ts = enable_tailscale_serve(new_state.port, https_port=https_port)
        if not ok_ts:
            console.print(f"[bold red]Errore Tailscale serve:[/bold red]\n{res_ts}")
            raise typer.Exit(code=1)
        new_state.tailscale_url = res_ts

    with console.status("[bold cyan]Riavvio llama-server con nuova configurazione di rete...[/bold cyan]"):
        ok, msg = start_background(new_cmd, new_state)

    if not ok:
        console.print(f"[bold red]{msg}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[green]{msg}[/green]")
    _print_connection_card(new_state, ts=ts)


@app.command()
def status() -> None:
    """Mostra stato del server, modelli caricati, telemetria RTX 4090 e Tailscale."""
    gpu = query_gpu()
    ts = get_tailscale_status()
    state = get_running_state()

    _print_gpu_banner(gpu)
    if gpu and gpu.processes:
        proc_str = ", ".join(
            f"{Path(p.name.split()[0]).name} (PID {p.pid}: {p.used_mib} MiB)" for p in gpu.processes
        )
        console.print(f"[dim]Processi GPU compute: {proc_str}[/dim]")
    console.print("")

    # Tailscale summary
    if ts.running:
        online_peers = sum(1 for p in ts.peers if p.online)
        serve_data = get_tailscale_serve_status()
        serve_active = bool(serve_data.get("Web") or serve_data.get("TCP"))
        serve_badge = "[bold green]ATTIVO[/bold green]" if serve_active else "[dim]inattivo[/dim]"
        console.print(
            f"[bold]Tailscale:[/bold] [green]Online[/green]  "
            f"IP: [cyan]{ts.ipv4}[/cyan]  "
            f"DNS: [cyan]{ts.dns_name or ts.hostname}[/cyan]  "
            f"Peer online: {online_peers}/{len(ts.peers)}  "
            f"Serve HTTPS: {serve_badge}"
        )
    else:
        console.print(f"[bold]Tailscale:[/bold] [yellow]Non attivo[/yellow] ({ts.error or ts.backend_state})")
    console.print("")

    if state is None:
        console.print(Panel("Nessun server `llama-server` avviato da llmctl.", title="Server", border_style="yellow", expand=False))
        return

    hcode, hdata = api_health(state.port, api_key=state.api_key)
    health_str = "[bold green]OK[/bold green]" if hcode == 200 else f"[yellow]HTTP {hcode}[/yellow]"
    console.print(f"[bold]Health endpoint:[/bold] {health_str}")
    _print_connection_card(state, ts=ts)

    mcode, mdata = api_models(state.port, api_key=state.api_key)
    if mcode == 200 and isinstance(mdata, dict) and mdata.get("data"):
        mtbl = Table(title="Modelli Esposti (/models)", box=box.SIMPLE_HEAVY)
        mtbl.add_column("Model ID", style="cyan")
        mtbl.add_column("Stato", justify="center")
        for item in mdata["data"]:
            mid = str(item.get("id", "?"))
            st = (item.get("status") or {}).get("value", "ready")
            color = {"loaded": "bold green", "ready": "green", "loading": "yellow", "sleeping": "blue", "unloaded": "dim"}.get(st, "white")
            mtbl.add_row(mid, f"[{color}]{st}[/{color}]")
        console.print(mtbl)

    scode, sdata = api_slots(state.port, api_key=state.api_key)
    if scode == 200 and isinstance(sdata, list):
        busy = sum(1 for s in sdata if s.get("is_processing"))
        console.print(f"[dim]Slot attivi: {busy}/{len(sdata)}[/dim]")


@app.command()
def unload(
    model: Optional[str] = typer.Argument(None, help="ID modello da scaricare (omesso = scarica tutti)."),
    stop_if_single: bool = typer.Option(False, "--stop", help="Se in single-model mode, arresta il server per liberare VRAM."),
) -> None:
    """Libera immediatamente la VRAM della RTX 4090 (es. prima di giocare)."""
    state = get_running_state()
    if state is None:
        console.print("[yellow]Nessun server attivo.[/yellow]")
        return

    if state.mode == "single":
        if stop_if_single:
            ok, msg = stop_server(disable_expose=False)
            console.print(f"[green]{msg}[/green]" if ok else f"[yellow]{msg}[/yellow]")
            return
        console.print("[yellow]In Single-Model Mode il modello resta legato al processo.[/yellow]")
        console.print("Esegui `llmctl unload --stop` o `llmctl stop` per liberare subito la VRAM.")
        return

    if model:
        code, resp = api_unload_model(state.port, model, api_key=state.api_key)
        if code == 200:
            console.print(f"[green]Modello scaricato dalla VRAM:[/green] [cyan]{model}[/cyan]")
        else:
            console.print(f"[bold red]Errore unload (HTTP {code}):[/bold red] {resp}")
            raise typer.Exit(code=1)
    else:
        unloaded, errors = api_unload_all(state.port, api_key=state.api_key)
        if unloaded:
            console.print(f"[green]Scaricati dalla VRAM:[/green] {', '.join(unloaded)}")
        elif not errors:
            console.print("[dim]Nessun modello era attualmente caricato in VRAM.[/dim]")
        for err in errors:
            console.print(f"[red]Errore:[/red] {err}")

    time.sleep(0.5)
    _print_gpu_banner(query_gpu())


@app.command()
def load(
    model: str = typer.Argument(..., help="ID modello o sottostringa (es. q4, q5) da precaricare in VRAM."),
) -> None:
    """Precarica un modello specifico in VRAM (Router Mode)."""
    state = get_running_state()
    if state is None:
        console.print("[yellow]Nessun server attivo. Avvia con `llmctl start --router`.[/yellow]")
        raise typer.Exit(code=1)

    mcode, mdata = api_models(state.port, api_key=state.api_key)
    target_id = model
    if mcode == 200 and isinstance(mdata, dict):
        ids = [str(x.get("id", "")) for x in mdata.get("data") or []]
        if model not in ids:
            matches = [i for i in ids if model.lower() in i.lower()]
            if len(matches) == 1:
                target_id = matches[0]

    with console.status(f"[bold cyan]Caricamento {target_id} in VRAM...[/bold cyan]"):
        code, resp = api_load_model(state.port, target_id, api_key=state.api_key)

    if code == 200:
        console.print(f"[green]Modello pronto in VRAM:[/green] [cyan]{target_id}[/cyan]")
        _print_gpu_banner(query_gpu())
    else:
        console.print(f"[bold red]Errore load (HTTP {code}):[/bold red] {resp}")
        raise typer.Exit(code=1)


@app.command()
def watch(
    interval: float = typer.Option(0.4, "--interval", "-i", help="Intervallo di aggiornamento in secondi (default: 0.4)."),
    lines: int = typer.Option(16, "--lines", "-n", help="Numero di righe di log visibili nel pannello inferiore."),
) -> None:
    """Dashboard live: tok/s in tempo reale, MTP accept rate, RTX 4090 e log in diretta."""
    state = get_running_state()
    if state is None:
        console.print("[yellow]Nessun server llama-server attivo. Avvialo prima con `llmctl start`.[/yellow]")
        raise typer.Exit(code=1)
    run_watch_dashboard(console, state, interval=interval, log_lines=lines)


@app.command()
def logs(
    lines: int = typer.Option(60, "--lines", "-n", help="Numero di righe da mostrare."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Segui i log in tempo reale."),
) -> None:
    """Visualizza i log di llama-server."""
    if not LOG_FILE.exists():
        console.print(f"[yellow]Nessun file di log trovato in {LOG_FILE}[/yellow]")
        return
    if follow:
        try:
            subprocess.run(["tail", "-n", str(lines), "-f", str(LOG_FILE)], check=False)
        except KeyboardInterrupt:
            pass
    else:
        console.print(tail_log(LOG_FILE, lines=lines))


@app.command()
def test(
    model: Optional[str] = typer.Argument(None, help="Model ID da testare (opzionale)."),
    prompt: str = typer.Option("Spiega in una frase cos'è FlashAttention.", "--prompt", "-p"),
    max_tokens: int = typer.Option(80, "--max-tokens", "-n"),
) -> None:
    """Invia una richiesta OpenAI-compatible di test e misura latenza e tok/s."""
    state = get_running_state()
    if state is None:
        console.print("[yellow]Nessun server attivo. Avvialo prima con `llmctl start`.[/yellow]")
        raise typer.Exit(code=1)

    target_model = model
    if not target_model:
        mcode, mdata = api_models(state.port, api_key=state.api_key)
        if mcode == 200 and isinstance(mdata, dict) and mdata.get("data"):
            # Prefer an already-loaded model, otherwise the first one
            items = mdata["data"]
            loaded = [x["id"] for x in items if (x.get("status") or {}).get("value") == "loaded"]
            target_model = loaded[0] if loaded else items[0]["id"]
        else:
            target_model = (state.model_id or "default").split(",")[0].strip()

    with console.status(f"[bold cyan]Test inferenza su {target_model}...[/bold cyan]"):
        code, data, elapsed = api_test_chat(
            state.port, target_model, api_key=state.api_key, prompt=prompt, max_tokens=max_tokens
        )

    if code != 200 or not isinstance(data, dict):
        console.print(f"[bold red]Test fallito (HTTP {code}):[/bold red] {data}")
        raise typer.Exit(code=1)

    choices = data.get("choices") or []
    content = ""
    if choices:
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or msg.get("reasoning_content") or "").strip()

    timings = data.get("timings") or {}
    pp_tps = timings.get("prompt_per_second")
    tg_tps = timings.get("predicted_per_second")
    usage = data.get("usage") or {}

    console.print(Panel(content or "[dim](risposta vuota)[/dim]", title=f"Risposta — {target_model}", border_style="cyan"))
    stats = [f"Tempo totale: [bold]{elapsed:.2f}s[/bold]"]
    if pp_tps:
        stats.append(f"Prompt: [bold green]{pp_tps:.1f} tok/s[/bold green]")
    if tg_tps:
        stats.append(f"Generazione: [bold green]{tg_tps:.1f} tok/s[/bold green]")
        save_benchmark(target_model, gen_tps=float(tg_tps), prompt_tps=float(pp_tps or 0.0))
    if usage.get("completion_tokens"):
        stats.append(f"Token generati: {usage['completion_tokens']}")
    console.print("  |  ".join(stats))


def build_claude_env(
    base_url: str,
    model_id: str,
    api_key: str,
    *,
    ctx_size: int | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated process-only environment for Claude Code without touching ~/.claude/."""
    env = dict(os.environ if base_env is None else base_env)
    env["ANTHROPIC_BASE_URL"] = base_url.rstrip("/")
    env["ANTHROPIC_AUTH_TOKEN"] = api_key or "sk-local"
    env.pop("ANTHROPIC_API_KEY", None)
    env["ANTHROPIC_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model_id
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = model_id
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    if ctx_size and ctx_size > 0:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(ctx_size)
        # Keep output reservation balanced so autocompact retains generous headroom
        # above Claude Code's ~38K-40K system+tools baseline (while staying well above reasoning_budget=4096).
        if ctx_size <= 32768:
            max_out = 4096
        elif ctx_size <= 65536:
            max_out = 8192
        elif ctx_size <= 98304:
            max_out = 12288
        else:
            max_out = 16384
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_out)
    return env


CLAUDE_SAFE_ALLOWED_TOOLS: tuple[str, ...] = (
    # Read-only / inspection / local filesystem helpers
    "Bash(ls)",
    "Bash(ls *)",
    "Bash(pwd)",
    "Bash(cat *)",
    "Bash(head *)",
    "Bash(tail *)",
    "Bash(wc *)",
    "Bash(find *)",
    "Bash(grep *)",
    "Bash(rg *)",
    "Bash(tree *)",
    "Bash(file *)",
    "Bash(stat *)",
    "Bash(du *)",
    "Bash(df *)",
    "Bash(which *)",
    "Bash(echo *)",
    "Bash(printf *)",
    "Bash(diff *)",
    "Bash(sort *)",
    "Bash(uniq *)",
    "Bash(mkdir *)",
    "Bash(touch *)",
    "Bash(cp *)",
    "Bash(mv *)",
    # Python / JS / Rust / Go / C build, lint & test runners
    "Bash(python *)",
    "Bash(python3 *)",
    "Bash(pytest)",
    "Bash(pytest *)",
    "Bash(uv *)",
    "Bash(ruff *)",
    "Bash(mypy *)",
    "Bash(sqlite3 *)",
    "Bash(node *)",
    "Bash(npm test*)",
    "Bash(npm run *)",
    "Bash(npx *)",
    "Bash(cargo test*)",
    "Bash(cargo check*)",
    "Bash(cargo build*)",
    "Bash(go test*)",
    "Bash(go build*)",
    "Bash(make *)",
    "Bash(cmake *)",
    # Read-only git inspection
    "Bash(git status*)",
    "Bash(git diff*)",
    "Bash(git log*)",
    "Bash(git show*)",
    "Bash(git branch*)",
    "Bash(git rev-parse*)",
    "Bash(git ls-files*)",
    "Bash(git check-ignore*)",
    # Non-destructive cache & test artifact cleanup
    "Bash(rm -rf __pycache__*)",
    "Bash(rm -r __pycache__*)",
    "Bash(rm -rf */__pycache__*)",
    "Bash(rm -rf .pytest_cache*)",
    "Bash(rm -rf .mypy_cache*)",
    "Bash(rm -rf .ruff_cache*)",
    "Bash(rm -rf .cache*)",
    "Bash(rm -f *.pyc*)",
    "Bash(rm -f *.db*)",
    "Bash(rm -f *.sqlite*)",
    "Bash(rm -f *.tmp*)",
    "Bash(rm *.db*)",
    "Bash(rm *.sqlite*)",
    # Localhost-only HTTP smoke tests
    "Bash(curl *127.0.0.1*)",
    "Bash(curl *localhost*)",
)


def build_claude_permission_args(mode: str, extra_args: list[str] | None = None) -> list[str]:
    """Build isolated Claude Code CLI permission flags without touching ~/.claude/.

    Modes:
    - "safe": auto-approve file edits (`acceptEdits`) + curated non-destructive shell commands.
    - "all":  bypass all permission prompts (`--dangerously-skip-permissions`).
    - "ask":  manual confirmation for every action (`--permission-mode manual`).
    """
    extra = extra_args or []
    explicit_flags = {"--permission-mode", "--dangerously-skip-permissions", "--allowedTools", "--allowed-tools"}
    if any(arg in explicit_flags or arg.startswith("--permission-mode=") for arg in extra):
        return []

    norm = mode.lower().strip()
    if norm == "all":
        return ["--dangerously-skip-permissions"]
    if norm == "ask":
        return ["--permission-mode", "manual"]
    if norm == "safe":
        return [
            "--permission-mode",
            "acceptEdits",
            "--allowedTools",
            ",".join(CLAUDE_SAFE_ALLOWED_TOOLS),
        ]
    raise ValueError(f"Modalità permessi non valida: {mode!r} (usa: safe, all, ask)")


@app.command(
    name="claude",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run_claude(
    ctx: typer.Context,
    model: Optional[str] = typer.Option(None, "--model", "-m", help="ID modello o sottostringa (es. qwen4, q4)."),
    url: Optional[str] = typer.Option(None, "--url", help="Override Base URL (default: server locale attivo)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Override API key Bearer."),
    permissions: Optional[str] = typer.Option(
        None,
        "--permissions",
        "-P",
        help="Profilo permessi: safe (default: edit file + comandi non distruttivi) | all (tutto) | ask (manuale).",
    ),
    safe: bool = typer.Option(
        False,
        "--safe",
        help="Autorizza edit file e comandi non distruttivi (comportamento di default).",
    ),
    allow_all: bool = typer.Option(
        False,
        "--allow-all",
        "--yolo",
        help="Autorizza TUTTI i comandi e azioni senza conferme (--dangerously-skip-permissions).",
    ),
    ask: bool = typer.Option(
        False,
        "--ask",
        help="Chiedi conferma manuale per ogni modifica e comando (--permission-mode manual).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Mostra env e comando senza lanciare claude."),
) -> None:
    """Lancia Claude Code agganciato al modello attivo (solo per questa sessione, senza toccare ~/.claude)."""
    flag_choices = [name for name, active in (("safe", safe), ("all", allow_all), ("ask", ask)) if active]
    if len(flag_choices) > 1 or (permissions is not None and flag_choices):
        console.print("[bold red]Errore:[/bold red] specifica un solo profilo permessi (`--safe`, `--allow-all`, `--ask` oppure `--permissions`).")
        raise typer.Exit(code=1)
    perm_mode = (permissions or (flag_choices[0] if flag_choices else "safe")).lower().strip()
    if perm_mode not in ("safe", "all", "ask"):
        console.print(f"[bold red]Modalità permessi non valida:[/bold red] {perm_mode!r}. Usa: safe, all, ask.")
        raise typer.Exit(code=1)

    claude_bin = shutil.which("claude")
    if not claude_bin:
        fallback = Path.home() / ".local" / "bin" / "claude"
        if fallback.is_file():
            claude_bin = str(fallback)
    if not claude_bin and not dry_run:
        console.print("[bold red]Errore:[/bold red] eseguibile `claude` non trovato nel PATH.")
        raise typer.Exit(code=1)

    cfg = load_config()
    state = get_running_state()

    if url is None and state is None:
        console.print("[yellow]Nessun server `llama-server` attivo.[/yellow]")
        console.print("Avvialo prima con `llmctl start`, oppure passa `--url https://...`.")
        raise typer.Exit(code=1)

    base_url = url.rstrip("/") if url else f"http://127.0.0.1:{state.port}"  # type: ignore[union-attr]
    effective_key = api_key if api_key is not None else (state.api_key if state else cfg.api_key)

    target_model = model
    available_ids: list[str] = []
    if state is not None and url is None:
        mcode, mdata = api_models(state.port, api_key=effective_key)
        if mcode == 200 and isinstance(mdata, dict) and mdata.get("data"):
            items = mdata["data"]
            available_ids = [str(x.get("id", "")) for x in items if x.get("id")]
            if target_model:
                if target_model not in available_ids:
                    matches = [i for i in available_ids if target_model.lower() in i.lower()]
                    if len(matches) == 1:
                        target_model = matches[0]
            else:
                loaded = [
                    str(x["id"])
                    for x in items
                    if (x.get("status") or {}).get("value") in ("loaded", "ready")
                ]
                if loaded:
                    target_model = loaded[0]
                elif len(available_ids) == 1:
                    target_model = available_ids[0]
                elif available_ids and not dry_run:
                    for idx, mid in enumerate(available_ids, start=1):
                        console.print(f"  [yellow]{idx}[/yellow]. [cyan]{mid}[/cyan]")
                    choice = IntPrompt.ask(
                        "Scegli modello per Claude Code",
                        choices=[str(i) for i in range(1, len(available_ids) + 1)],
                        default=1,
                    )
                    target_model = available_ids[choice - 1]
                elif available_ids:
                    target_model = available_ids[0]

    if not target_model:
        if state and state.model_id:
            target_model = state.model_id.split(",")[0].strip()
        else:
            console.print("[bold red]Specifica un modello con `--model <id>`.[/bold red]")
            raise typer.Exit(code=1)

    detected_ctx: int | None = None
    if state is not None and url is None:
        scode, sdata = api_slots(state.port, api_key=effective_key)
        if scode == 200 and isinstance(sdata, list) and sdata and isinstance(sdata[0], dict):
            n_ctx = int(sdata[0].get("n_ctx") or 0)
            if n_ctx > 0:
                detected_ctx = n_ctx

    env = build_claude_env(base_url, target_model, effective_key, ctx_size=detected_ctx)
    extra_args = list(ctx.args)
    perm_args = build_claude_permission_args(perm_mode, extra_args)
    cmd = [claude_bin or "claude", *perm_args, "--model", target_model, *extra_args]

    ctx_note = f"  ctx={detected_ctx:,}" if detected_ctx else ""
    perm_label = {
        "safe": "[green]safe[/green] (edit + comandi non distruttivi)",
        "all": "[bold yellow]ALL[/bold yellow] (--dangerously-skip-permissions)",
        "ask": "[dim]ask[/dim] (conferma manuale)",
    }[perm_mode]
    if dry_run:
        console.print(f"[bold]Base URL:[/bold] {env['ANTHROPIC_BASE_URL']}")
        console.print(f"[bold]Modello:[/bold]  [cyan]{target_model}[/cyan]{ctx_note}")
        console.print(f"[bold]Permessi:[/bold] {perm_label}")
        console.print(f"[bold]Comando:[/bold]  {shlex.join(cmd)}")
        console.print("[dim](Isolato tramite variabili d'ambiente e flag del solo processo — ~/.claude non viene modificato.)[/dim]")
        return

    console.print(
        f"[bold green]Avvio Claude Code (isolato)[/bold green] → [cyan]{target_model}[/cyan]{ctx_note}  "
        f"permessi={perm_label} "
        f"[dim]@ {base_url} (~/.claude invariato)[/dim]"
    )
    rc = subprocess.run(cmd, env=env, check=False).returncode
    raise typer.Exit(code=rc)


def build_opencode_env(
    base_url: str,
    model_ids: list[str],
    active_model: str,
    api_key: str,
    *,
    ctx_size: int | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated process-only environment for OpenCode without touching ~/.config/opencode/."""
    env = dict(os.environ if base_env is None else base_env)
    api_base = base_url.rstrip("/")
    if not api_base.endswith("/v1"):
        api_base = f"{api_base}/v1"

    effective_ctx = ctx_size if (ctx_size and ctx_size > 0) else 65536
    effective_out = min(16384, max(4096, effective_ctx // 4))

    models_map: dict[str, dict[str, object]] = {}
    for mid in (model_ids or [active_model]):
        models_map[mid] = {
            "name": mid,
            "limit": {
                "context": effective_ctx,
                "output": effective_out,
            },
        }
    if active_model not in models_map:
        models_map[active_model] = {
            "name": active_model,
            "limit": {
                "context": effective_ctx,
                "output": effective_out,
            },
        }

    oc_config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"llmctl/{active_model}",
        "provider": {
            "llmctl": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "RTX 4090 (llmctl)",
                "options": {
                    "baseURL": api_base,
                    "apiKey": api_key or "sk-local",
                },
                "models": models_map,
            }
        },
    }
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(oc_config)
    return env


@app.command(
    name="opencode",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run_opencode(
    ctx: typer.Context,
    model: Optional[str] = typer.Option(None, "--model", "-m", help="ID modello o sottostringa (es. qwen4, q4)."),
    url: Optional[str] = typer.Option(None, "--url", help="Override Base URL (default: server locale attivo)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Override API key Bearer."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Mostra config inline e comando senza lanciare opencode."),
) -> None:
    """Lancia OpenCode agganciato al modello attivo (solo per questa sessione, senza toccare ~/.config/opencode)."""
    oc_bin = shutil.which("opencode")
    if not oc_bin:
        for fallback in (
            Path.home() / ".opencode" / "bin" / "opencode",
            Path.home() / ".local" / "bin" / "opencode",
        ):
            if fallback.is_file():
                oc_bin = str(fallback)
                break
    if not oc_bin and not dry_run:
        console.print("[bold red]Errore:[/bold red] eseguibile `opencode` non trovato nel PATH.")
        console.print("Puoi installarlo con:\n  [cyan]curl -fsSL https://opencode.ai/install | bash[/cyan]")
        raise typer.Exit(code=1)

    cfg = load_config()
    state = get_running_state()

    if url is None and state is None:
        console.print("[yellow]Nessun server `llama-server` attivo.[/yellow]")
        console.print("Avvialo prima con `llmctl start`, oppure passa `--url https://...`.")
        raise typer.Exit(code=1)

    base_url = url.rstrip("/") if url else f"http://127.0.0.1:{state.port}"  # type: ignore[union-attr]
    effective_key = api_key if api_key is not None else (state.api_key if state else cfg.api_key)

    target_model = model
    available_ids: list[str] = []
    if state is not None and url is None:
        mcode, mdata = api_models(state.port, api_key=effective_key)
        if mcode == 200 and isinstance(mdata, dict) and mdata.get("data"):
            items = mdata["data"]
            available_ids = [str(x.get("id", "")) for x in items if x.get("id")]
            if target_model:
                if target_model not in available_ids:
                    matches = [i for i in available_ids if target_model.lower() in i.lower()]
                    if len(matches) == 1:
                        target_model = matches[0]
            else:
                loaded = [
                    str(x["id"])
                    for x in items
                    if (x.get("status") or {}).get("value") in ("loaded", "ready")
                ]
                if loaded:
                    target_model = loaded[0]
                elif len(available_ids) == 1:
                    target_model = available_ids[0]
                elif available_ids and not dry_run:
                    for idx, mid in enumerate(available_ids, start=1):
                        console.print(f"  [yellow]{idx}[/yellow]. [cyan]{mid}[/cyan]")
                    choice = IntPrompt.ask(
                        "Scegli modello per OpenCode",
                        choices=[str(i) for i in range(1, len(available_ids) + 1)],
                        default=1,
                    )
                    target_model = available_ids[choice - 1]
                elif available_ids:
                    target_model = available_ids[0]

    if not target_model:
        if state and state.model_id:
            target_model = state.model_id.split(",")[0].strip()
        else:
            console.print("[bold red]Specifica un modello con `--model <id>`.[/bold red]")
            raise typer.Exit(code=1)

    detected_ctx: int | None = None
    if state is not None and url is None:
        scode, sdata = api_slots(state.port, api_key=effective_key)
        if scode == 200 and isinstance(sdata, list) and sdata and isinstance(sdata[0], dict):
            n_ctx = int(sdata[0].get("n_ctx") or 0)
            if n_ctx > 0:
                detected_ctx = n_ctx

    env = build_opencode_env(
        base_url,
        available_ids or [target_model],
        target_model,
        effective_key,
        ctx_size=detected_ctx,
    )
    extra_args = list(ctx.args)
    # Detect OpenCode v2 (uses --standalone for isolated private server & config-driven default model)
    is_v2 = True
    if oc_bin:
        try:
            vres = subprocess.run([oc_bin, "--version"], capture_output=True, text=True, timeout=3, check=False)
            ver_out = (vres.stdout or vres.stderr).strip()
            if " 1." in ver_out or ver_out.startswith("1."):
                is_v2 = False
        except (subprocess.SubprocessError, OSError):
            pass

    if is_v2:
        # In OpenCode v2, --standalone runs a private isolated server that reads OPENCODE_CONFIG_CONTENT
        # and uses "model": "llmctl/<target_model>" from that config without touching the background service.
        # Pass the current directory explicitly when launching the TUI so OpenCode doesn't default to $HOME.
        v2_subcommands = {
            "upgrade", "update", "uninstall", "acp", "api", "debug", "auth",
            "mcp", "plugin", "models", "stats", "mini", "run", "session",
            "service", "reload", "machine", "pair", "serve",
        }
        has_subcmd = bool(extra_args and extra_args[0] in v2_subcommands)
        has_positional_dir = any(not a.startswith("-") for a in extra_args)

        cmd = [oc_bin or "opencode", *extra_args]
        if "--standalone" not in cmd and "--server" not in cmd:
            cmd.append("--standalone")
        if not has_subcmd and not has_positional_dir:
            cmd.append(str(Path.cwd()))
    else:
        cmd = [oc_bin or "opencode", "--model", f"llmctl/{target_model}", *extra_args]

    ctx_note = f"  ctx={detected_ctx:,}" if detected_ctx else ""
    if dry_run:
        console.print(f"[bold]Base URL:[/bold] {base_url}/v1")
        console.print(f"[bold]Modello:[/bold]  [cyan]llmctl/{target_model}[/cyan]{ctx_note}")
        console.print(f"[bold]Comando:[/bold]  {shlex.join(cmd)}")
        console.print(Panel(Syntax(json.dumps(json.loads(env["OPENCODE_CONFIG_CONTENT"]), indent=2), "json", theme="monokai"), title="OPENCODE_CONFIG_CONTENT (solo processo)"))
        console.print("[dim](Isolato tramite OPENCODE_CONFIG_CONTENT — ~/.config/opencode non viene modificato.)[/dim]")
        return

    console.print(
        f"[bold green]Avvio OpenCode (isolato)[/bold green] → [cyan]llmctl/{target_model}[/cyan]{ctx_note} "
        f"[dim]@ {base_url}/v1 (~/.config/opencode invariato)[/dim]"
    )
    rc = subprocess.run(cmd, env=env, check=False).returncode
    raise typer.Exit(code=rc)


@app.command()
def bench(
    model: Optional[str] = typer.Argument(None, help="Model ID o sottostringa (es. q4, q5, q8)."),
    prompt_tokens: int = typer.Option(512, "--prompt", "-p", help="Numero token di prompt."),
    gen_tokens: int = typer.Option(128, "--gen", "-n", help="Numero token da generare."),
    repetitions: int = typer.Option(3, "--reps", "-r", help="Numero di ripetizioni."),
    kv: Optional[str] = typer.Option(None, "--kv", help="Quantizzazione KV cache (default: da config)."),
) -> None:
    """Esegue llama-bench sulla RTX 4090 per misurare i tok/s reali del modello."""
    cfg = load_config()
    _ensure_binary(cfg.llama_bench_bin, "llama-bench")

    found = discover_models(cfg.models_path)
    if not found:
        console.print(f"[bold red]Nessun modello trovato in {cfg.models_path}[/bold red]")
        raise typer.Exit(code=1)

    selected: ModelInfo | None
    if model is None:
        for idx, m in enumerate(found, start=1):
            console.print(f"  [yellow]{idx}[/yellow]. [cyan]{m.model_id}[/cyan] ({m.size_gib:.1f} GiB)")
        choice = IntPrompt.ask("Modello da testare", choices=[str(i) for i in range(1, len(found) + 1)], default=1)
        selected = found[choice - 1]
    else:
        selected = resolve_model(model, found)
        if selected is None:
            console.print(f"[bold red]Modello non trovato:[/bold red] {model!r}")
            raise typer.Exit(code=1)

    gpu = query_gpu()
    kv_type = kv or cfg.kv_cache_type
    plan = plan_model_runtime(selected, gpu, kv_type=kv_type, cpu_threads=cfg.cpu_threads)

    cmd = [
        str(cfg.llama_bench_bin),
        "-m", str(selected.path),
        "-p", str(prompt_tokens),
        "-n", str(gen_tokens),
        "-r", str(repetitions),
        "-b", str(cfg.batch_size),
        "-ub", str(cfg.ubatch_size),
        "-fa", "1",
        "-ctk", plan.kv_type,
        "-ctv", plan.kv_type,
        "-t", str(cfg.cpu_threads),
    ]
    if plan.fit == "hybrid":
        cmd.extend(["-fitt", str(cfg.vram_safety_margin_mib)])
    else:
        cmd.extend(["-ngl", "999"])

    console.print(f"[bold cyan]Benchmark:[/bold cyan] {shlex.join(cmd)}\n")
    env = os.environ.copy()
    if Path("/usr/local/cuda/lib64").is_dir():
        env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    rc = subprocess.run(cmd, env=env, check=False).returncode
    raise typer.Exit(code=rc)


@app.command()
def presets(
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Percorso file presets.ini da scrivere."),
    kv: Optional[str] = typer.Option(None, "--kv", help="Tipo KV cache (q8_0, q4_0, f16)."),
    think_budget: Optional[int] = typer.Option(None, "--think-budget", help="Budget max token per <think> (default: 4096; -1 = illimitato, 0 = OFF)."),
    preserve_reasoning: Optional[bool] = typer.Option(None, "--preserve-reasoning/--no-preserve-reasoning", help="Mantieni i blocchi <think> storici nel contesto (default: OFF)."),
    exclude_hybrid: bool = typer.Option(False, "--exclude-hybrid", help="Escludi modelli che superano la VRAM."),
    write: bool = typer.Option(True, "--write/--no-write", help="Scrive il file su disco."),
) -> None:
    """Genera e mostra presets.ini ottimizzato per tutti i modelli rilevati."""
    cfg = load_config()
    gpu = query_gpu()
    found = discover_models(cfg.models_path)
    if not found:
        console.print(f"[yellow]Nessun modello trovato in {cfg.models_path}[/yellow]")
        raise typer.Exit(code=1)

    ini_text, _plans = render_presets_ini(
        found,
        cfg,
        gpu,
        kv_type=kv,
        reasoning_budget=think_budget,
        preserve_reasoning=preserve_reasoning,
        include_hybrid=not exclude_hybrid,
    )
    target = output or PRESETS_FILE
    if write:
        write_presets_ini(target, ini_text)
        console.print(f"[green]Scritto {target}[/green]")
    console.print(Panel(Syntax(ini_text, "ini", theme="monokai"), title=str(target)))


@app.command()
def update(
    reconfigure: bool = typer.Option(False, "--reconfigure", help="Riesegui anche cmake configure (sm_89 + native)."),
) -> None:
    """Aggiorna llama.cpp da GitHub e ricompila llama-server e llama-bench per RTX 4090."""
    cfg = load_config()
    repo = cfg.llama_cpp_path
    if not (repo / ".git").exists():
        console.print(f"[bold red]Repository git non trovato in {repo}[/bold red]")
        raise typer.Exit(code=1)

    env = os.environ.copy()
    if Path("/usr/local/cuda/bin").is_dir():
        env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"

    console.print(f"[cyan]git pull in {repo}...[/cyan]")
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True, env=env)

    if reconfigure or not (repo / "build" / "build.ninja").exists():
        console.print("[cyan]Configurazione CMake (CUDA sm_89 + GGML_NATIVE)...[/cyan]")
        subprocess.run(
            [
                "cmake",
                "-S", str(repo),
                "-B", str(repo / "build"),
                "-G", "Ninja",
                "-DGGML_CUDA=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=89",
                "-DGGML_NATIVE=ON",
            ],
            check=True,
            env=env,
        )

    jobs = str(os.cpu_count() or 16)
    console.print(f"[cyan]Compilazione llama-server e llama-bench (-j{jobs})...[/cyan]")
    subprocess.run(
        [
            "cmake",
            "--build", str(repo / "build"),
            "--config", "Release",
            "--target", "llama-server", "llama-bench",
            "-j", jobs,
        ],
        check=True,
        env=env,
    )
    console.print("[bold green]Aggiornamento completato![/bold green]")


@app.command()
def service(
    system: bool = typer.Option(
        False,
        "--system",
        help="Genera unit systemd di sistema (/etc/systemd/system, ideale per Wake-on-LAN prima del login).",
    ),
    expose_mode: str = typer.Option(
        "tailscale-bind",
        "--expose",
        "-e",
        help="Bind del servizio: local | tailscale-bind | lan.",
    ),
    install: bool = typer.Option(False, "--install", help="Installa la unit utente in ~/.config/systemd/user/."),
) -> None:
    """Genera (o installa) la unit systemd per avviare il Router Server automaticamente."""
    cfg = load_config()
    _ensure_binary(cfg.llama_server_bin, "llama-server")
    gpu = query_gpu()
    found = discover_models(cfg.models_path)
    if not found:
        console.print(f"[yellow]Nessun modello trovato in {cfg.models_path}[/yellow]")
        raise typer.Exit(code=1)

    ini_text, _ = render_presets_ini(found, cfg, gpu)
    write_presets_ini(PRESETS_FILE, ini_text)

    ts = get_tailscale_status()
    bind_host, host_err = resolve_bind_host(expose_mode, ts=ts)
    if host_err:
        console.print(f"[bold red]Errore rete:[/bold red] {host_err}")
        raise typer.Exit(code=1)

    unit_text = render_systemd_unit(
        cfg,
        PRESETS_FILE,
        host=bind_host,
        port=cfg.port,
        api_key=cfg.api_key,
        idle_seconds=cfg.idle_unload_seconds,
        user_mode=not system,
    )

    if system:
        unit_out = CONFIG_FILE.parent / "llama-server.service"
        unit_out.parent.mkdir(parents=True, exist_ok=True)
        unit_out.write_text(unit_text, encoding="utf-8")
        console.print(Panel(Syntax(unit_text, "ini", theme="monokai"), title="Unit systemd (system — Wake-on-LAN)"))
        console.print("[bold]Per installarla e attivarla al boot (prima del login):[/bold]")
        console.print(f"  sudo cp {unit_out} /etc/systemd/system/llama-server.service")
        console.print("  sudo systemctl daemon-reload")
        console.print("  sudo systemctl enable --now llama-server")
        if expose_mode == "tailscale-bind":
            console.print("\n[bold]Regole firewalld per tailscale0:[/bold]")
            for line in firewalld_hint_for_tailscale(cfg.port):
                console.print(f"  {line}")
        return

    user_unit_path = Path.home() / ".config" / "systemd" / "user" / "llama-server.service"
    console.print(Panel(Syntax(unit_text, "ini", theme="monokai"), title=str(user_unit_path)))
    if install:
        user_unit_path.parent.mkdir(parents=True, exist_ok=True)
        user_unit_path.write_text(unit_text, encoding="utf-8")
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        console.print(f"[green]Unit installata in {user_unit_path}[/green]")
        console.print("Attivala con: [cyan]systemctl --user enable --now llama-server[/cyan]")
    else:
        console.print("Aggiungi `--install` per scriverla in ~/.config/systemd/user/ o `--system` per il boot headless.")


@app.command()
def config(
    set_items: list[str] = typer.Option([], "--set", "-s", help="Imposta chiave=valore (es. --set port=8080 --set api_key=sk-xyz)."),
    reset: bool = typer.Option(False, "--reset", help="Ripristina i valori predefiniti."),
) -> None:
    """Visualizza o modifica la configurazione persistente (~/.config/llmctl/config.toml)."""
    cfg = AppConfig() if reset else load_config()
    if reset:
        save_config(cfg)
        console.print(f"[green]Configurazione ripristinata in {CONFIG_FILE}[/green]")

    if set_items:
        fields = AppConfig.__dataclass_fields__
        for item in set_items:
            if "=" not in item:
                console.print(f"[red]Formato non valido:[/red] {item!r} (usa chiave=valore)")
                raise typer.Exit(code=1)
            k, v = item.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k not in fields:
                console.print(f"[red]Chiave sconosciuta:[/red] {k!r}. Valide: {', '.join(fields)}")
                raise typer.Exit(code=1)
            cur = getattr(cfg, k)
            if isinstance(cur, bool):
                setattr(cfg, k, v.lower() in ("1", "true", "yes", "on", "si", "sì"))
            elif isinstance(cur, int):
                setattr(cfg, k, int(v))
            elif isinstance(cur, float):
                setattr(cfg, k, float(v))
            else:
                setattr(cfg, k, v)
        save_config(cfg)
        console.print(f"[green]Configurazione salvata in {CONFIG_FILE}[/green]")

    tbl = Table(title=f"Configurazione ({CONFIG_FILE})", box=box.ROUNDED)
    tbl.add_column("Chiave", style="cyan")
    tbl.add_column("Valore", style="bold")
    for k, v in asdict(cfg).items():
        tbl.add_row(k, str(v))
    console.print(tbl)


if __name__ == "__main__":
    app()
