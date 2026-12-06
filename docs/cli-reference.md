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
- `--kv <auto|q8_0|q4_0|f16|bf16>` — quantizzazione della KV cache (default `auto`: usa `q8_0` se ≥ 96K entrano in VRAM, altrimenti passa a `q4_0` FlashAttention nativo per arrivare a 96K–128K)
- `--cache-ram <MiB>` — RAM per prompt cache multi-agente (default: auto ~50% della RAM di sistema, fino a 32 GiB sui 64 GB)
- `--mtp / --no-mtp` — forza attivazione o disattivazione di `draft-mtp` (default `spec-draft-n-max = 4`, `p-min = 0.8`)
- `--vision / --no-vision` — abilita o disabilita Vision (`mmproj`) se disponibile (con offload automatico su CPU `--no-mmproj-offload` quando la VRAM è stretta)
- `--think-budget <int>` — tetto massimo di token per il blocco `<think>` (`4096` di default; `-1` = illimitato, `0` = disabilitato). Garantisce che i modelli thinking (es. Qwen4) chiudano sempre `</think>` evitando risposte vuote durante la compaction di Claude Code / OpenCode
- `--preserve-reasoning / --no-preserve-reasoning` — controlla se mantenere i blocchi `<think>` dei turni passati nella cronologia (default: OFF, ovvero `--no-reasoning-preserve`, per non gonfiare il contesto nelle sessioni agentiche)
- `-np, --parallel <int>` — numero slot paralleli (default `1` per massima banda singolo utente)
- `--idle <sec>` — secondi di inattività prima di scaricare la VRAM (`0` = disabilitato)
- `--api-key <key>` — chiave Bearer API (`""` per disabilitare autenticazione)
- `--exclude-hybrid` — in Router Mode esclude i modelli che superano la VRAM fisica
- `--replace` — arresta e sostituisce un server già attivo
- `--inhibit / --no-inhibit` — impedisce la sospensione automatica del PC (via `systemd-inhibit --what=sleep:idle` + `kde-inhibit --power` su KDE Plasma) finché il server è attivo; al termine o con `llmctl stop` il blocco viene rilasciato automaticamente (default: attivo)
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

### `llmctl claude`
Lancia **Claude Code** agganciato al server/modello `llama-server` attivo (tramite API Anthropic nativa `/v1/messages`), **senza modificare `~/.claude/`**: usa esclusivamente variabili d'ambiente e flag CLI isolati al singolo processo (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_*_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`). Quando esegui normalmente `claude`, continua a usare la tua configurazione standard.

Profili permessi (isolati alla sessione, evitano anche l'avviso *Auto mode can't check actions* su server locale):
- **Default (`--safe` / `-P safe`)**: usa `--permission-mode acceptEdits` + whitelist `--allowedTools` per comandi non distruttivi (`ls`, `grep`, `python3`, `pytest`, `uv`, `git status/diff/log`, `rm -rf __pycache__*`, `rm -f *.db*`, `curl` su `localhost`/`127.0.0.1`, ecc.), chiedendo conferma solo per operazioni potenzialmente distruttive.
- **`--allow-all` / `--yolo` (`-P all`)**: autorizza tutto senza conferme (`--dangerously-skip-permissions`).
- **`--ask` (`-P ask`)**: richiede conferma manuale per ogni modifica e comando (`--permission-mode manual`).

```bash
llmctl claude                                  # Avvio interattivo (default: --safe, non distruttivo)
llmctl claude --allow-all                      # Autorizza tutto senza conferme (--yolo)
llmctl claude --ask                            # Conferma manuale per ogni azione
llmctl claude -m qwen4                         # Seleziona un modello specifico (Router Mode)
llmctl claude -- -p "Spiega questo progetto"   # Inoltra argomenti extra a claude
llmctl claude --dry-run                        # Mostra comando senza avviarlo
```

### `llmctl opencode`
Lancia **OpenCode** (se installato nel `PATH`) agganciato al server/modello `llama-server` attivo, **senza modificare `~/.config/opencode/`**: inietta la configurazione esclusivamente tramite la variabile d'ambiente `OPENCODE_CONFIG_CONTENT` sul singolo processo (registrando tutti i modelli esposti da `/models` e il limite di contesto esatto da `/slots`).

```bash
llmctl opencode                                # Avvio interattivo sul modello attivo
llmctl opencode -m qwen4                       # Seleziona un modello specifico
llmctl opencode -- run "Spiega questo repo"    # Inoltra argomenti extra a opencode
llmctl opencode --dry-run                      # Mostra JSON inline e comando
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

1. **Parsing GGUF nativo (inclusi MoE & Qwen4 PLE/Engram):** legge `block_count`, `attention.head_count_kv` (inclusi array per layer e `full_attention_interval`), `expert_count`, `key_length`, `value_length`, `context_length`, rileva automaticamente le teste **MTP** e calcola la dimensione esatta dei tensori lazy (`per_layer_token_embd.weight` su tutti gli shard).
2. **SSD/RAM Lazy Streaming automatico per Qwen4 / PLE:** sui modelli con tabella `per_layer_token_embd` (es. Qwen4-35B-A3B), `llmctl` sottrae automaticamente la tabella PLE dal peso VRAM stimato e passa `--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU`, mantenendo i pesi MoE in VRAM e leggendo le righe PLE on-demand da NVMe / Linux page cache.
3. **Pianificazione VRAM & KV dinamica (`kv = auto`):** interroga `nvidia-smi` per leggere la VRAM realmente libera (tenendo conto dell'overhead di KDE Plasma e del workspace di picco) e sceglie `q8_0` se ≥ 96K token entrano comodamente, oppure `q4_0` simmetrico (FlashAttention nativo) per portare `Q4_K_P` fino a **96K–128K** e `Q5_K_P` a **24K–48K** in Full VRAM con `--fit on --fit-target 1024`.
4. **Prompt Cache RAM automatica (`--cache-ram`):** dimensionata automaticamente su ~50% della RAM di sistema (fino a **32 GiB** sui 64 GB DDR5), eliminando le espulsioni di cache durante workflow multi-agente paralleli.
5. **Modalità ibrida intelligente (es. `Q8_K_P` 30 GB o MoE Q4/Q5/Q6):** imposta `n-gpu-layers = auto` con `--fit on`, limita i thread CPU ai soli **core fisici** (`cpu_threads = 16` sul Ryzen 9 7950X3D) e per i modelli MoE a basso KV (come `Qwen4-35B-A3B`) imposta automaticamente **96K (`98,304`) token** di contesto in `q4_0` e `--moe-cache-mib 2048` per cachare in VRAM gli expert più usati.
6. **Guardrail automatici per modelli Thinking & Agentic (`--reasoning-budget 4096` + `--no-reasoning-preserve`):** applicati di default sia in Single-Model che in Router Mode (`presets.ini`), impediscono ai modelli reasoning di esaurire il contesto o fallire la compaction automatica su Claude Code e OpenCode (override possibili con `--think-budget` e `--preserve-reasoning` o via `llmctl config --set`).
7. **Parametri CUDA ad alte prestazioni:** `flash-attn = on`, `batch-size = 2048`, `ubatch-size = 512`, `parallel = 1` (con `--kv-unified` automatico se `parallel > 1`), `spec-draft-n-max = 4`, `--jinja`, `--metrics`.
