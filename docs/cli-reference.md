# Riferimento Completo CLI (`llmctl`)

Questa guida documenta tutti i comandi, i file di configurazione e le ottimizzazioni applicate automaticamente da `llmctl`.

---

## 1. File e Percorsi Gestiti

| Percorso | Descrizione |
|---|---|
| `~/.config/llmctl/config.toml` | Configurazione persistente (`models_dir`, `port`, `api_key`, parametri default) |
| `~/.config/llmctl/presets.ini` | File preset v1 generato per `llama-server --models-preset` (Router Mode) |
| `~/.config/llmctl/llama-server.service` | Unit systemd generata con `llmctl service --system` |
| `~/.local/state/llmctl/state.json` | Stato del processo attivo (PID, porta, esposizione, URL Tailscale) |
| `~/.local/state/llmctl/llama-server.log` | Log completo di stdout/stderr di `llama-server` |

---

## 2. Comandi Principali

### `llmctl models`
Scansiona `models_dir` (file `.gguf` nella cartella principale e nelle sottocartelle di 1° livello, gestendo multi-shard e `mmproj`), legge gli header GGUF v2/v3 senza caricare i pesi e stima il fit reale sulla VRAM libera attuale della GPU.

```bash
llmctl models
llmctl models --kv q4_0          # Stima con KV cache 4-bit (contesti ancora più grandi)
llmctl models --no-mtp --json    # Output JSON per script/automazioni
```

### `llmctl start [MODELLO]`
Avvia `llama-server` in modalità interattiva, modello singolo oppure Router Mode.

```bash
# Menu interattivo (scegli Router Mode o modello singolo + esposizione)
llmctl start

# Avvio rapido per sottostringa univoca (es. q4, q5, q8) o percorso file .gguf
llmctl start q4 --expose tailscale --watch
llmctl start q5 --ctx 24576 --kv q8_0 --expose local
llmctl start q8 --expose local --fg

# Router Mode: espone tutti i modelli con hot-swap automatico e auto-unload
llmctl start --router --expose tailscale

# Anteprima comando e presets.ini senza avviare nulla
llmctl start --router --dry-run
```

Opzioni principali:
- `-r, --router` — avvia in Router Mode (`--models-preset` + `--models-max 1`)
- `-e, --expose <local|tailscale|tailscale-bind|lan>` — modalità di esposizione rete
- `-p, --port <int>` — porta locale (default `8080`)
- `--ts-port <int>` — porta HTTPS per `tailscale serve` (default `443`)
- `-c, --ctx <int>` — override della finestra di contesto
- `--kv <q8_0|q4_0|f16|bf16>` — quantizzazione della KV cache
- `--mtp / --no-mtp` — forza attivazione o disattivazione di `draft-mtp`
- `-np, --parallel <int>` — numero slot paralleli (default `1` per massima banda singolo utente)
- `--idle <sec>` — secondi di inattività prima di scaricare la VRAM (`0` = disabilitato)
- `--api-key <key>` — chiave Bearer API (`""` per disabilitare autenticazione)
- `--exclude-hybrid` — in Router Mode esclude i modelli che superano la VRAM fisica
- `--replace` — arresta e sostituisce un server già attivo
- `-w, --watch` — apre subito la dashboard live dopo l'avvio
- `--fg` — esecuzione in foreground con log sul terminale (Ctrl+C arresta e pulisce `tailscale serve`)
- `--dry-run` — stampa `presets.ini` e comando finale senza avviare il processo

### `llmctl expose <MODO>`
Cambia l'esposizione di rete su un server già in esecuzione:
```bash
llmctl expose tailscale        # Attiva Tailscale HTTPS senza riavviare il modello!
llmctl expose off              # Torna a 127.0.0.1 (senza riavviare se già su localhost)
llmctl expose tailscale-bind   # Riavvia con bind su 127.0.0.1,<IP-Tailscale>
llmctl expose lan              # Riavvia con bind su 0.0.0.0
```

### `llmctl watch` e `llmctl logs`
Monitoraggio in tempo reale:
```bash
llmctl watch                   # Dashboard live: tok/s, sparkline, MTP %, RTX 4090 e log
llmctl watch -i 0.25 -n 20     # Refresh ogni 250ms, 20 righe di log
llmctl logs -f                 # Solo log grezzi in diretta (tail -f)
llmctl logs -n 100             # Ultime 100 righe di log
```

### `llmctl status`, `llmctl load`, `llmctl unload`, `llmctl stop`, `llmctl restart`
Controllo del ciclo di vita e gestione VRAM:
```bash
llmctl status                  # Stato server, GPU, Tailscale, modelli esposti e slot
llmctl load q4                 # Precarica un modello in VRAM (Router Mode)
llmctl unload                  # Svuota subito la VRAM (Router Mode, server resta attivo)
llmctl unload --stop           # Svuota VRAM arrestando anche un server Single-Model
llmctl stop                    # Arresta llama-server e spegne tailscale serve
llmctl restart                 # Riavvia con l'ultima configurazione usata
```

### `llmctl test` e `llmctl bench`
Verifica API end-to-end e benchmark puro con `llama-bench`:
```bash
llmctl test
llmctl test --prompt "Scrivi una funzione Python per quicksort." --max-tokens 120
llmctl bench q4 -p 512 -n 128 -r 3
```

### `llmctl presets`, `llmctl service`, `llmctl update`, `llmctl config`
Manutenzione e configurazione:
```bash
llmctl presets                 # Genera e stampa ~/.config/llmctl/presets.ini
llmctl service --system        # Genera unit systemd di sistema (Wake-on-LAN)
llmctl service --install       # Installa unit systemd utente (~/.config/systemd/user)
llmctl update                  # git pull + ricompilazione Ninja per RTX 4090 (sm_89)
llmctl config                  # Mostra tutte le impostazioni correnti
llmctl config --set api_key=sk-mia-chiave --set idle_unload_seconds=1200
llmctl config --reset          # Ripristina i default
```

---

## 3. Come funziona l'ottimizzazione automatica

1. **Parsing GGUF nativo:** legge `block_count`, `attention.head_count_kv` (inclusi array per layer e `full_attention_interval` per architetture ibride come Qwen 3.5 / 3.8 con DeltaNet), `key_length`, `value_length`, `context_length` e rileva automaticamente le teste **MTP** (`nextn_predict_layers` o tensori `mtp`/`blk.<N>`).
2. **Pianificazione VRAM dinamica:** interroga `nvidia-smi` per leggere la VRAM realmente libera (tenendo conto dell'overhead di KDE Plasma o altre app aperte) e sceglie automaticamente il `ctx-size` massimo sicuro mantenendo un margine (`vram_safety_margin_mib = 1024`) più `--fit on --fit-target 1024` come rete di sicurezza anti-OOM.
3. **Modalità ibrida intelligente (es. `Q8_K_P` 30 GB):** imposta `n-gpu-layers = auto` con `--fit on` (massimizzando i layer in VRAM), limita i thread CPU ai soli **core fisici** (`cpu_threads = 16` sul Ryzen 9 7950X3D, evitando il degrado SMT) e disattiva MTP sull'offload PCIe.
4. **Parametri CUDA ad alte prestazioni:** `flash-attn = on`, `cache-type-k/v = q8_0`, `batch-size = 2048`, `ubatch-size = 512`, `parallel = 1`, `cache-reuse = 256`, `--jinja`, `--metrics`.
