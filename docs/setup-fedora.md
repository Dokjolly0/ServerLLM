# Guida al Setup su Fedora Linux (RTX 4090 + llama.cpp)

Questa guida copre la preparazione completa di una workstation Fedora Linux con **NVIDIA RTX 4090 (24 GB VRAM)** e CPU ad alte prestazioni (es. AMD Ryzen 9 7950X3D) per eseguire `llama.cpp` al massimo delle prestazioni.

---

## 1. Regole VRAM su RTX 4090 (24 GB)

L'obiettivo principale è mantenere i pesi del modello e la KV Cache interamente in VRAM, evitando il collo di bottiglia del bus PCIe:

| Quantizzazione (modelli 27B–32B) | Dimensione su disco | Comportamento su RTX 4090 | Contesto consigliato (KV `q8_0`) |
|---|---:|---|---|
| **Q4_K_P** *(consigliata)* | ~16.7–17.9 GiB | **100% Full VRAM** + MTP Speculative Decoding | **48K – 64K** |
| **Q5_K_P** | ~18.8–20.2 GiB | **Full / Tight VRAM** (dipende dall'uso desktop KDE) | **16K – 24K** |
| **Q8_K_P** | ~29.3–31.5 GiB | **Hybrid GPU+CPU** (`--fit on` + core fisici CPU) | **16K** (qualità massima, più lento) |

> **Storage:** conserva sempre i file `.gguf` attivi su **SSD NVMe locale** (es. `/home/Dokjolly/llm/`). Evita NAS/SMB/NFS per l'inferenza live. Non comprimere i `.gguf` in archivi ZIP/tar.gz per il backup (i pesi quantizzati hanno entropia massima).

---

## 2. Persistence Mode NVIDIA

Abilita il demone ufficiale `nvidia-persistenced` per azzerare la latenza di inizializzazione a freddo della GPU (sopravvive ai riavvii, a differenza del solo `nvidia-smi -pm 1`):

```bash
sudo systemctl enable --now nvidia-persistenced
nvidia-smi --query-gpu=name,persistence_mode,memory.total --format=csv
```

---

## 3. Installazione CUDA Toolkit (con driver RPM Fusion)

Su Fedora, quando i driver NVIDIA sono installati tramite **RPM Fusion** (`akmod-nvidia`), è fondamentale aggiungere il repository ufficiale CUDA di NVIDIA **escludendo i pacchetti driver** per prevenire conflitti con il kernel.

Se il repo `fedora45` non contiene ancora `cuda-toolkit`, utilizza `fedora44` (pienamente compatibile):

```bash
# 1. Aggiungi il repository CUDA NVIDIA
sudo dnf config-manager addrepo \
  --from-repofile=https://developer.download.nvidia.com/compute/cuda/repos/fedora44/$(uname -m)/cuda-fedora44.repo

# 2. Escludi i pacchetti driver NVIDIA (gestiti da RPM Fusion)
sudo dnf config-manager setopt \
  cuda-fedora44-$(uname -m).exclude=nvidia-driver*,cuda-drivers*,nvidia-modprobe,nvidia-persistenced,nvidia-settings,nvidia-libXNVCtrl*,nvidia-xconfig,nvidia-open,nvidia-imex,nvidia-kmod-common,libnvidia-fbc,kmod-nvidia-*-dkms,nvidia-fs*,nvidia-gds*,xorg-x11-nvidia*

# 3. Pulisci cache e installa il solo CUDA Toolkit
sudo dnf clean all
sudo dnf -y install cuda-toolkit
```

Aggiungi `nvcc` e le librerie CUDA al profilo shell:

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' >> ~/.bashrc
source ~/.bashrc
nvcc --version
```

---

## 4. Compilazione di `llama.cpp` per RTX 4090 (`sm_89`)

Installa le dipendenze di build (se non già presenti):

```bash
sudo dnf install -y gcc-c++ cmake ninja-build git libcurl-devel
```

Clona e compila con target esplicito **Ada Lovelace (`89`)** e istruzioni CPU native (**AVX-512 / VNNI / BF16**):

```bash
cd /projects/ServerLLM
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DGGML_NATIVE=ON

cmake --build build --config Release --target llama-server llama-bench -j$(nproc)
./build/bin/llama-server --version
```

*(Nota: se una versione futura di GCC non fosse ancora riconosciuta da `nvcc`, aggiungi `-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler"` al comando `cmake -B build ...`.)*

Per aggiornare e ricompilare in seguito basta eseguire:

```bash
llmctl update
```

---

## 5. Download veloce dei modelli GGUF (Hugging Face + Xet)

Per saturare la banda in download senza limiti:

```bash
uv tool install "huggingface_hub[hf_xet]"
hf auth login

mkdir -p ~/llm
HF_XET_HIGH_PERFORMANCE=1 hf download \
  HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF \
  Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf \
  --local-dir ~/llm
```

Verifica integrità opzionale:

```bash
ls -lh ~/llm
sha256sum ~/llm/*.gguf > ~/llm/checksums.sha256
```

---

## 6. Installazione di `llmctl`

```bash
cd /projects/ServerLLM
uv tool install --force --editable .
llmctl --version
llmctl models
```

---

## 7. Note per dual-boot Windows 11 (setup alternativo)

Se utilizzi anche Windows 11 sulla stessa workstation:
- Scarica dalle release ufficiali di `ggml-org/llama.cpp` i pacchetti `llama-bXXXX-bin-win-cuda-12.x-x64.zip` e `cudart-llama-bin-win-cuda-12.x-x64.zip` estraendoli in `C:\Apps\llama.cpp\`.
- Aggiungi `C:\Apps\llama.cpp\` e `C:\Models\` alle **Esclusioni di Windows Defender** per evitare che `MsMpEng.exe` rallenti il caricamento via `mmap`.
- Esponi la porta 8080 solo sull'interfaccia virtuale Tailscale:
  ```powershell
  New-NetFirewallRule -DisplayName "LlamaServer Tailscale" -Direction Inbound -Protocol TCP -LocalPort 8080 -InterfaceAlias "Tailscale" -Action Allow
  ```
