import os
from pathlib import Path

# Ensure localhost traffic bypasses any system proxy (SOCKS/HTTP)
for var in ("no_proxy", "NO_PROXY"):
    existing = os.environ.get(var, "")
    entries = set(existing.split(",")) if existing else set()
    entries.update({"127.0.0.1", "localhost", "0.0.0.0"})
    os.environ[var] = ",".join(entries)

# Use cached HuggingFace models only (no network calls to huggingface.co)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

LLAMA_SERVER_HOST = "0.0.0.0"
LLAMA_SERVER_PORT = 8080

HEALTH_URL = f"http://127.0.0.1:{LLAMA_SERVER_PORT}/health"
PROPS_URL = f"http://127.0.0.1:{LLAMA_SERVER_PORT}/props"
HEALTH_TIMEOUT = 5

SERVICE_NAME = "llama-server"

SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
}

GLMOCR_CONFIG = Path(__file__).parent.parent.parent / "glmocr_config.yaml"

GLMOCR_KWARGS: dict = {
    "mode": "selfhosted",
    "config_path": str(GLMOCR_CONFIG),
    "ocr_api_host": LLAMA_SERVER_HOST,
    "ocr_api_port": LLAMA_SERVER_PORT,
    "layout_device": "cuda",
}
