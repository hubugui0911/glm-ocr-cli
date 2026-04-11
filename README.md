# glm-ocr-cli

Local OCR pipeline CLI powered by [GLM-OCR](https://github.com/zai-org/GLM-OCR) + [PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors).

```
Input (PDF/Image)
  → PP-DocLayoutV3 (GPU) — detect 25 layout region types, crop
    → GLM-OCR VLM (GPU via llama.cpp) — per-region text/table/formula OCR
      → Markdown + JSON output
```

**Performance**: ~21s for a 23-page PDF (warm cache, RTX 5060 Ti 16GB, F16 model, flash attention).

## Prerequisites

| Item | Requirement |
|------|-------------|
| OS | Linux (tested on WSL2) |
| GPU | NVIDIA with CUDA support, 16GB VRAM (RTX 5060 Ti tested) |
| Conda | miniforge3 or miniconda with `glm_ocr` environment |
| llama.cpp | Compiled with CUDA + flash attention (`~/github/llama.cpp/build/bin/llama-server`) |
| Model files | `~/models/gguf/GLM-OCR/GLM-OCR-f16.gguf` + `mmproj-GLM-OCR-Q8_0.gguf` |

### Setting up the conda environment

```bash
conda create -n glm_ocr python=3.12 -c conda-forge
conda activate glm_ocr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install "glmocr[selfhosted]"
```

## Installation

```bash
conda activate glm_ocr
cd ~/myProject/glm-ocr-cli
pip install -e .
```

### Install systemd user service

```bash
mkdir -p ~/.config/llama.cpp
mkdir -p ~/.config/systemd/user
cp systemd/models.ini ~/.config/llama.cpp/
cp systemd/glm-ocr-server.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable glm-ocr-server  # optional: auto-start on login
```

## Usage

### Process a file

```bash
# Output Markdown (default)
glm-ocr-cli process paper.pdf

# Output JSON
glm-ocr-cli process scan.png --format json

# Output both Markdown and JSON
glm-ocr-cli process document.pdf --format all
```

Output files are written to the same directory as the input:

- `paper.pdf → paper.md`
- `scan.png → scan.json`
- `document.pdf → document.md + document.json`

The first run automatically starts the llama-server service if it's not running.

### Manage the service

```bash
glm-ocr-cli service status   # Check if service is active and healthy
glm-ocr-cli service start    # Start the service
glm-ocr-cli service stop     # Stop the service
```

### Other

```bash
glm-ocr-cli --version        # Show version
glm-ocr-cli --help           # Show help
```

## Configuration

### llama.cpp server (models.ini)

The VLM backend is configured via `~/.config/llama.cpp/models.ini` (router mode):

```ini
version = 1

[glm-ocr]
model = /home/zheng/models/gguf/GLM-OCR/GLM-OCR-f16.gguf
mmproj = /home/zheng/models/gguf/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf
c = 65536
n-gpu-layers = 99
flash-attn = on
np = 16
sleep-idle-seconds = 300
load-on-startup = true
```

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `model` | F16 GGUF | VLM model (full precision for quality) |
| `mmproj` | Q8_0 GGUF | Vision projector (Q8 sufficient for projection) |
| `c` | 65536 | Total KV cache context (65536 / 16 slots = 4096 per slot) |
| `n-gpu-layers` | 99 | All layers on GPU |
| `flash-attn` | on | Flash attention (critical for VRAM savings) |
| `np` | 16 | Parallel slots for concurrent VLM requests |
| `sleep-idle-seconds` | 300 | Auto-unload model after 5 min idle |
| `load-on-startup` | true | Pre-load model on service start |

### OCR pipeline (glmocr_config.yaml)

The OCR pipeline config at `glmocr_config.yaml` controls layout detection and VLM API settings. Key settings:

| Setting | Value | Purpose |
|---------|-------|---------|
| `layout.device` | cuda (via config.py) | PP-DocLayout runs on GPU |
| `layout.batch_size` | 1 | Images per layout forward pass |
| `max_workers` | 32 | Max parallel VLM recognition workers |
| `ocr_api.connection_pool_size` | 128 | HTTP connection pool for VLM requests |

### CLI config (config.py)

Internal settings in `src/glm_ocr_cli/config.py`:

| Constant | Default | Purpose |
|----------|---------|---------|
| `LLAMA_SERVER_HOST` | `127.0.0.1` | llama-server host |
| `LLAMA_SERVER_PORT` | `8080` | llama-server port |
| `MODELS_PRESET` | `~/.config/llama.cpp/models.ini` | Router preset file |
| `HEALTH_POLL_MAX_WAIT` | `120` | Max seconds to wait for service startup |
| `SUPPORTED_EXTENSIONS` | `.pdf .png .jpg .jpeg .tiff .tif .bmp` | Accepted input formats |

## Supported input formats

PDF, PNG, JPEG, TIFF, BMP. Multi-page PDFs are processed page-by-page.

## Architecture

```
glm-ocr-cli process <file>
  │
  ├─ service.py: GET /health → auto systemctl --user start if needed
  │
  ├─ pipeline.py:
  │   ├─ validate_input() — check file exists + extension
  │   ├─ run_ocr() → batch_pipeline.run_ocr() (chunked pipeline)
  │   └─ write_output() — write .md/.json to input directory
  │
  └─ cli.py: typer CLI with Rich output formatting

batch_pipeline.py (core):
  Phase 1: PageLoader → PP-DocLayoutV3 (GPU) — layout detection, 5 pages/chunk
  Phase 2: ThreadPoolExecutor — concurrent VLM recognition for all regions
  Overlap: phase 1 and phase 2 run in parallel across chunks

systemd (user unit):
  glm-ocr-server.service
    └─ llama-server --models-preset (router mode)
       └─ glm-ocr model instance (lazy loaded, auto-sleep after 5 min)
```
