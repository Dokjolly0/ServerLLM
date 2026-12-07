"""Tailscale network inspection, on-demand HTTPS serve, and LAN IP utilities."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass, field


@dataclass
class TailscalePeer:
    hostname: str
    dns_name: str
    ipv4: str
    os: str
    online: bool


@dataclass
class TailscaleStatus:
    installed: bool = False
    running: bool = False
    backend_state: str = "Unknown"
    hostname: str = ""
    dns_name: str = ""
    ipv4: str = ""
    tailnet: str = ""
    https_enabled: bool = False  # tailnet has HTTPS certificates (CertDomains) → `tailscale serve` usable
    peers: list[TailscalePeer] = field(default_factory=list)
    error: str | None = None


def get_lan_ip() -> str | None:
    """Return the primary local LAN IPv4 address without sending network traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    return None


def get_tailscale_status() -> TailscaleStatus:
    """Inspect local tailscaled status, IPv4, MagicDNS name, and peers."""
    if not shutil.which("tailscale"):
        return TailscaleStatus(installed=False, error="tailscale non trovato nel PATH")

    try:
        res = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return TailscaleStatus(installed=True, error=str(exc))

    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip() or f"exit code {res.returncode}"
        return TailscaleStatus(installed=True, running=False, error=err)

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return TailscaleStatus(installed=True, error=f"JSON non valido da tailscale: {exc}")

    backend = str(data.get("BackendState", "Unknown"))
    self_node = data.get("Self") or {}
    ips = self_node.get("TailscaleIPs") or []
    ipv4 = next((ip for ip in ips if "." in ip), "")
    dns_name = str(self_node.get("DNSName", "")).rstrip(".")
    hostname = str(self_node.get("HostName", ""))
    tailnet = str((data.get("CurrentTailnet") or {}).get("Name", ""))

    peers: list[TailscalePeer] = []
    for peer_data in (data.get("Peer") or {}).values():
        p_ips = peer_data.get("TailscaleIPs") or []
        p_ipv4 = next((ip for ip in p_ips if "." in ip), "")
        peers.append(
            TailscalePeer(
                hostname=str(peer_data.get("HostName", "")),
                dns_name=str(peer_data.get("DNSName", "")).rstrip("."),
                ipv4=p_ipv4,
                os=str(peer_data.get("OS", "")),
                online=bool(peer_data.get("Online", False)),
            )
        )
    peers.sort(key=lambda p: (not p.online, p.hostname.lower()))

    return TailscaleStatus(
        installed=True,
        running=(backend == "Running" and bool(ipv4)),
        backend_state=backend,
        hostname=hostname,
        dns_name=dns_name,
        ipv4=ipv4,
        tailnet=tailnet,
        https_enabled=bool(data.get("CertDomains")),
        peers=peers,
    )


def get_tailscale_serve_status() -> dict[str, object]:
    """Return parsed `tailscale serve status --json` (empty dict if none/error)."""
    if not shutil.which("tailscale"):
        return {}
    try:
        res = subprocess.run(
            ["tailscale", "serve", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
        pass
    return {}


def format_tailscale_serve_url(ts: TailscaleStatus, https_port: int = 443) -> str:
    host = ts.dns_name or ts.ipv4 or "localhost"
    if https_port == 443:
        return f"https://{host}"
    return f"https://{host}:{https_port}"


TAILSCALE_HTTPS_DISABLED_MSG = (
    "HTTPS non è abilitato sul tailnet: `tailscale serve` resterebbe in attesa di conferma interattiva.\n"
    "Abilita MagicDNS + HTTPS Certificates su https://login.tailscale.com/admin/dns, "
    "oppure usa `--expose tailscale-bind` (HTTP diretto sull'IP 100.x, nessun HTTPS richiesto)."
)


def enable_tailscale_serve(local_port: int, https_port: int = 443) -> tuple[bool, str]:
    """Expose http://127.0.0.1:<local_port> privately on the tailnet over HTTPS."""
    ts = get_tailscale_status()
    if not ts.running:
        return False, ts.error or f"Tailscale non attivo (stato: {ts.backend_state}). Esegui `sudo tailscale up`."

    if not ts.https_enabled:
        return False, TAILSCALE_HTTPS_DISABLED_MSG

    cmd = ["tailscale", "serve", "--bg"]
    if https_port != 443:
        cmd.append(f"--https={https_port}")
    cmd.append(f"http://127.0.0.1:{local_port}")

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except subprocess.TimeoutExpired:
        return False, (
            "`tailscale serve` non ha risposto entro 15s (di solito attende l'attivazione di Serve/HTTPS "
            "dal pannello admin).\n" + TAILSCALE_HTTPS_DISABLED_MSG
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)

    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip()
        if "permission" in msg.lower() or "access denied" in msg.lower() or "operator" in msg.lower():
            user = os.environ.get("USER", "Dokjolly")
            msg += f"\nSuggerimento: abilita l'utente corrente come operatore Tailscale una volta sola con:\n  sudo tailscale set --operator={user}"
        return False, msg

    return True, format_tailscale_serve_url(ts, https_port=https_port)


def disable_tailscale_serve(https_port: int = 443) -> tuple[bool, str]:
    """Remove Tailscale HTTPS serve mapping for the given port."""
    if not shutil.which("tailscale"):
        return False, "tailscale non installato"
    cmd = ["tailscale", "serve", f"--https={https_port}", "off"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip()
        return False, msg
    return True, "Esposizione Tailscale HTTPS disattivata."


def resolve_bind_host(expose: str, ts: TailscaleStatus | None = None) -> tuple[str, str | None]:
    """Return (llama_server_host_arg, error_message)."""
    mode = expose.lower()
    if mode in ("local", "tailscale"):
        return "127.0.0.1", None
    if mode == "tailscale-bind":
        info = ts or get_tailscale_status()
        if not info.running or not info.ipv4:
            return "", info.error or "Tailscale non è connesso (impossibile trovare l'IP 100.x)."
        return f"127.0.0.1,{info.ipv4}", None
    if mode == "lan":
        return "0.0.0.0", None
    return "", f"Modalità di esposizione non valida: {expose!r} (usa: local, tailscale, tailscale-bind, lan)"


def firewalld_hint_for_tailscale(port: int) -> list[str]:
    return [
        "sudo firewall-cmd --zone=trusted --add-interface=tailscale0 --permanent",
        f"sudo firewall-cmd --zone=trusted --add-port={port}/tcp --permanent",
        "sudo firewall-cmd --reload",
    ]
