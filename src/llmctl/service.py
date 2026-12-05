"""systemd unit generation for headless / Wake-on-LAN operation."""

from __future__ import annotations

import getpass
from pathlib import Path

from llmctl.config import AppConfig


def render_systemd_unit(
    cfg: AppConfig,
    presets_path: Path,
    *,
    host: str,
    port: int,
    api_key: str,
    idle_seconds: int,
    user_mode: bool = True,
    prevent_sleep: bool = True,
) -> str:
    """Render a systemd unit file for llama-server in Router Mode."""
    exec_args: list[str] = []
    if prevent_sleep:
        exec_args.append(
            '/usr/bin/systemd-inhibit --what=sleep:idle --who=llmctl --why="llama-server active" --mode=block'
        )
    exec_args.extend([
        str(cfg.llama_server_bin),
        f"--models-preset {presets_path}",
        "--models-max 1",
        f"--host {host}",
        f"--port {port}",
        "--metrics",
    ])
    if api_key:
        exec_args.append(f'--api-key "{api_key}"')
    if idle_seconds > 0:
        exec_args.append(f"--sleep-idle-seconds {idle_seconds}")

    exec_start = " \\\n  ".join(exec_args)
    env_line = "Environment=LD_LIBRARY_PATH=/usr/local/cuda/lib64"

    if user_mode:
        return (
            "[Unit]\n"
            "Description=llama.cpp Router Server (RTX 4090) — managed by llmctl\n"
            "After=network-online.target\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            f"{env_line}\n"
            f"ExecStart={exec_start}\n"
            "Restart=on-failure\n"
            "RestartSec=5\n"
            "\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )

    username = getpass.getuser()
    return (
        "[Unit]\n"
        "Description=llama.cpp Router Server (RTX 4090) — managed by llmctl\n"
        "After=network-online.target tailscaled.service nvidia-persistenced.service\n"
        "Wants=network-online.target tailscaled.service nvidia-persistenced.service\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"User={username}\n"
        f"{env_line}\n"
        f"ExecStart={exec_start}\n"
        "Restart=always\n"
        "RestartSec=5\n"
        "\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
