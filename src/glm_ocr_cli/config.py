from pathlib import Path

LLAMA_SERVER_BIN = Path("/home/zheng/github/llama.cpp/build/bin/llama-server")
MODELS_PRESET = Path("/home/zheng/.config/llama.cpp/models.ini")

LLAMA_SERVER_HOST = "127.0.0.1"
LLAMA_SERVER_PORT = 8080

HEALTH_URL = f"http://{LLAMA_SERVER_HOST}:{LLAMA_SERVER_PORT}/health"
PROPS_URL = f"http://{LLAMA_SERVER_HOST}:{LLAMA_SERVER_PORT}/props"
HEALTH_TIMEOUT = 5
HEALTH_POLL_INTERVAL = 2
HEALTH_POLL_MAX_WAIT = 120

SERVICE_NAME = "glm-ocr-server"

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
