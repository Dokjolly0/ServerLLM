# llmctl — Server LLM Locale (llama.cpp + RTX 4090 + Tailscale)

CLI ad alte prestazioni per gestire `llama-server` su workstation Fedora con **NVIDIA RTX 4090 (24 GB)** e **Ryzen 9 7950X3D**, con pianificazione VRAM dinamica, auto-detect GGUF/MTP ed esposizione on-demand su **Tailscale** o **LAN**.

## Installazione

```bash
cd /projects/ServerLLM
uv tool install --editable .
```

## Comandi Principali

```bash
# 1. Ispeziona i modelli in ~/llm/ con stima VRAM live sulla RTX 4090 e rilevamento MTP
llmctl models

# 2. Avvio interattivo (scegli modello o Router Mode + esposizione di rete)
llmctl start

# 3. Avvio rapido di un modello specifico (sottostringa univoca, es. q4 / q5 / q8)
llmctl start q4 --expose tailscale
llmctl start q5 --ctx 24576 --expose local

# 4. Avvio in Router Mode (tutti i modelli, hot-swap in ~2s, auto-unload dopo 30 min)
llmctl start --router --expose tailscale

# 5. Accendi / spegni l'esposizione Tailscale al volo (senza riavviare il modello!)
llmctl expose tailscale       # HTTPS automatico tramite `tailscale serve` (consigliato)
llmctl expose tailscale-bind  # HTTP diretto legato solo a 127.0.0.1 + IP Tailscale 100.x
llmctl expose lan             # Esposto su 0.0.0.0:8080 (LAN + Tailscale)
llmctl expose off             # Torna solo locale (127.0.0.1:8080)

# 6. Monitoraggio live (tok/s in tempo reale, MTP %, RTX 4090 e log) o stato statico
llmctl watch
llmctl status
llmctl logs -f

# 7. Test end-to-end (risposta + tok/s) e benchmark llama-bench
llmctl test
llmctl bench q4

# 8. Libera subito la VRAM (es. prima di giocare)
llmctl unload           # scarica tutti i modelli in Router Mode
llmctl stop             # arresta il server e disattiva tailscale serve

# 9. Log, aggiornamento llama.cpp e servizio systemd (Wake-on-LAN)
llmctl logs -f
llmctl update
llmctl service --system --expose tailscale-bind
```

## Note su Tailscale

- **Modalità `tailscale` (consigliata — `tailscale serve`):**
  - `llama-server` resta in ascolto solo su `127.0.0.1:8080` (nessuna porta aperta in LAN né regole `firewalld`).
  - Tailscale fornisce HTTPS automatico su `https://pc-4090-fedora.<tailnet>.ts.net/v1`.
  - Se `tailscale serve` segnala un errore di permessi, autorizza una sola volta il tuo utente:
    ```bash
    sudo tailscale set --operator=$USER
    ```
- **Modalità `tailscale-bind`:**
  - `llama-server` fa bind solo su `127.0.0.1,<IP-Tailscale>` (es. `100.74.249.108:8080`).
  - Richiede l'apertura della porta 8080 sulla zona `trusted` di `firewalld` per `tailscale0`.

## Documentazione Completa

- [Setup su Fedora Linux (RTX 4090 + CUDA + llama.cpp)](docs/setup-fedora.md) — installazione CUDA Toolkit con RPM Fusion, compilazione `sm_89`, download modelli Xet e regole VRAM
- [Rete, Tailscale, Firewall e Wake-on-LAN](docs/networking-tailscale.md) — modalità `tailscale serve`, `tailscale-bind`, `firewalld` e servizio headless `systemd`
- [Riferimento Completo CLI (`llmctl`)](docs/cli-reference.md) — tutti i comandi, opzioni, file di configurazione e logica del pianificatore VRAM/MTP
- [Client, Web UI e Agent Harness](docs/clients-and-harnesses.md) — Open WebUI, Cherry Studio, Roo Code, Cline, OpenCode e troubleshooting

