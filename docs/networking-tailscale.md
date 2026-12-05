# Rete, Sicurezza, Tailscale e Wake-on-LAN

`llmctl` gestisce 4 modalità di esposizione esplicite, così il server resta isolato quando lavori solo in locale e può essere aperto alla tua rete privata Tailscale (o LAN) in un secondo.

---

## 1. Modalità di esposizione a confronto

| Modalità (`--expose`) | Bind `llama-server` | URL per client remoti | Firewall richiesto? | Quando usarla |
|---|---|---|---|---|
| `local` *(default)* | `127.0.0.1:8080` | Solo locale | No | Uso esclusivo sulla workstation |
| `tailscale` *(consigliata)* | `127.0.0.1:8080` + `tailscale serve` | `https://<host>.<tailnet>.ts.net/v1` | **No** | Accesso remoto sicuro con HTTPS automatico, zero porte aperte in LAN |
| `tailscale-bind` | `127.0.0.1,<IP-Tailscale>:8080` | `http://100.x.y.z:8080/v1` | Sì (`tailscale0`) | Client che preferiscono HTTP diretto o non usano HTTPS MagicDNS |
| `lan` | `0.0.0.0:8080` | `http://<IP-LAN>:8080/v1` e `http://100.x.y.z:8080/v1` | Sì (zona LAN) | Accesso da altri PC nella stessa rete domestica |

---

## 2. Configurazione Tailscale HTTPS (`tailscale serve`) — Consigliata

### Abilitazione una tantum
1. Assicurati che **MagicDNS** e **HTTPS Certificates** siano attivi nella console admin di Tailscale.
2. Verifica che `tailscaled` sia attivo al boot:
   ```bash
   sudo systemctl enable --now tailscaled
   tailscale status
   ```
3. Autorizza il tuo utente a gestire `tailscale serve` senza `sudo`:
   ```bash
   sudo tailscale set --operator=$USER
   ```

### Uso quotidiano (toggle al volo, senza riavviare il modello!)
```bash
# Avvia subito esposto su Tailscale HTTPS
llmctl start --router --expose tailscale

# Oppure attiva/disattiva Tailscale su un server già in esecuzione
llmctl expose tailscale
llmctl expose off
```

Se la porta HTTPS `443` è già occupata da un altro servizio sul tuo nodo, specifica una porta dedicata:

```bash
llmctl start q4 --expose tailscale --ts-port 8443
```

---

## 3. Configurazione Firewall per `tailscale-bind` (`firewalld`)

Se preferisci il bind diretto sull'IP Tailscale (`llmctl start --router --expose tailscale-bind`) senza aprire la porta sulla LAN, autorizza `tailscale0` nella zona `trusted` di `firewalld`:

```bash
sudo firewall-cmd --zone=trusted --add-interface=tailscale0 --permanent
sudo firewall-cmd --zone=trusted --add-port=8080/tcp --permanent
sudo firewall-cmd --reload
```

Verifica da un altro dispositivo della tailnet:

```bash
curl -H "Authorization: Bearer sk-tailnet-local" http://100.74.249.108:8080/v1/models
```

---

## 4. Modalità Headless, `systemd` e Wake-on-LAN

Per accendere la workstation da remoto tramite **Wake-on-LAN** (es. inviando un Magic Packet dal tuo Raspberry Pi sempre attivo su Tailscale) e avere subito il Router Server pronto prima ancora del login grafico:

### Genera e installa il servizio di sistema
```bash
llmctl service --system --expose tailscale-bind
```

Segui i comandi mostrati in output:

```bash
sudo cp ~/.config/llmctl/llama-server.service /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
sudo systemctl status llama-server
```

### Flusso operativo remoto tipico
1. **Accensione:** invii un pacchetto WoL dal Raspberry Pi (`wakeonlan <MAC-4090>`). GRUB avvia Fedora di default.
2. **Bootstrap (~20s):** salgono rete, `nvidia-persistenced`, `tailscaled` e `llama-server.service` (in stato idle, 0 MB VRAM occupati finché non arriva la prima richiesta).
3. **Inferenza:** il client invia la richiesta; Router Mode carica il modello richiesto in ~2 secondi sulla 4090.
4. **Rilascio automatico risorse:** dopo 30 minuti di inattività (`--sleep-idle-seconds 1800`) la VRAM viene svuotata automaticamente. Per spegnere la macchina da remoto:
   ```bash
   ssh Dokjolly@pc-4090-fedora sudo poweroff
   ```

*(Per un servizio legato solo alla tua sessione utente senza `sudo`, usa invece `llmctl service --install`.)*
