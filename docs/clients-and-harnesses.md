# Configurazione Client, Web UI e Agent Harness

`llama-server` espone API compatibili con lo standard **OpenAI** (`/v1/chat/completions`, `/v1/models`, `/v1/responses`, `/v1/embeddings`) e **Anthropic** (`/v1/messages`), quindi funziona con quasi qualsiasi client moderno.

---

## 1. Parametri di Connessione

| Campo | Con `tailscale` (HTTPS Serve) | Con `tailscale-bind` (HTTP IP) | In Locale |
|---|---|---|---|
| **Base URL** | `https://pc-4090-fedora.<tailnet>.ts.net/v1` | `http://100.74.249.108:8080/v1` | `http://127.0.0.1:8080/v1` |
| **API Key** | `sk-tailnet-local` *(o quella in `llmctl config`)* | `sk-tailnet-local` | `sk-tailnet-local` |
| **Model ID** | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P` | *(uguale, oppure scegli da `/v1/models`)* | *(uguale)* |

Test rapido da qualsiasi dispositivo nella tailnet:

```bash
curl -H "Authorization: Bearer sk-tailnet-local" \
  https://pc-4090-fedora.<tailnet>.ts.net/v1/models
```

---

## 2. Chat Quotidiana & Multi-Dispositivo (PC + Smartphone + Tablet)

### Opzione A: Web UI integrata di `llama-server` (zero configurazione)
È già compilata dentro `llama-server`:
- Locale: `http://127.0.0.1:8080`
- Tailscale HTTPS: `https://pc-4090-fedora.<tailnet>.ts.net`

Include streaming, blocchi reasoning/thinking, allegati e cambio modello in Router Mode. La cronologia resta salvata localmente nel browser.

### Opzione B: Open WebUI (consigliata per cronologia sincronizzata 24/7)
Se hai un **NAS** o un **Raspberry Pi** sempre acceso sulla tailnet, l'architettura migliore è ospitare **Open WebUI** lì (via Docker/Podman) e puntarlo all'endpoint Tailscale della workstation con RTX 4090:
- Cronologia unica sincronizzata tra PC Linux, Windows e Android (installabile come PWA).
- Puoi rileggere le chat anche quando il PC con la 4090 è spento.
- Configurazione in Open WebUI → *Impostazioni Admin → Connessioni → OpenAI API*:
  - **URL:** `https://pc-4090-fedora.<tailnet>.ts.net/v1`
  - **Key:** `sk-tailnet-local`

---

## 3. App Desktop Native (Linux / Windows / macOS)

Se preferisci un'app desktop installata sui singoli PC:
- **Cherry Studio** *(consigliata)*: veloce, open-source, gestisce nativamente i blocchi reasoning di Qwen/DeepSeek, server MCP locali e basi di conoscenza. Aggiungi un provider **OpenAI Compatible** con Base URL e API Key sopra.
- **AnythingLLM Desktop**: ideale se il focus principale è il RAG su cartelle di documenti locali.

---

## 4. Agent Harness & Coding (IDE e Terminale)

Gli agent harness (che leggono file, eseguono comandi bash ed editano codice) vanno eseguiti **sul PC client dove si trova il progetto**, collegati alla RTX 4090 remota come backend di inferenza.

`llmctl` abilita automaticamente `--jinja`, garantendo il supporto nativo al **tool calling** dei modelli Qwen.

### Estensioni IDE (VS Code / JetBrains)
- **Roo Code / Cline:**
  - *API Provider:* `OpenAI Compatible`
  - *Base URL:* `https://pc-4090-fedora.<tailnet>.ts.net/v1`
  - *API Key:* `sk-tailnet-local`
  - *Model ID:* `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P`
- **Continue:** aggiungi il modello in `~/.continue/config.yaml` con `provider: openai`, `apiBase` e `apiKey`.

### Harness da Terminale (CLI)
- **Claude Code (`claude`, via `llmctl claude`):** la build di `llama-server` espone nativamente `/v1/messages`. Con `llmctl claude` avvii Claude Code puntato al modello locale attivo in modo 100% isolato (solo variabili d'ambiente di sessione, senza alterare `~/.claude/`):
  ```bash
  llmctl start Qwen4-35B-A3B-UD-IQ4_XS --expose local
  llmctl claude
  ```
- **OpenCode / Aider / `deepseek-harness`:** imposta le variabili d'ambiente standard OpenAI-compatible sul PC client:
  ```bash
  export OPENAI_BASE_URL="https://pc-4090-fedora.<tailnet>.ts.net/v1"
  export OPENAI_API_KEY="sk-tailnet-local"
  ```

---

## 5. Risoluzione Problemi Rapida

- **`Connection refused` da client remoto:** verifica con `llmctl status` che l'esposizione non sia `local`. Per passare a Tailscale HTTPS al volo: `llmctl expose tailscale`.
- **Errore permessi su `tailscale serve`:** esegui una volta sulla workstation `sudo tailscale set --operator=$USER`.
- **Timeout su `http://100.x.y.z:8080` (`tailscale-bind`):** assicurati di aver aperto la porta 8080 su `tailscale0` in `firewalld` (vedi [networking-tailscale.md](networking-tailscale.md)).
- **OOM GPU quando avvii `Q5_K_P`:** chiudi app pesanti in VRAM (browser/giochi) oppure riduci il contesto (`llmctl start q5 --ctx 16384` o `--kv q4_0`).
