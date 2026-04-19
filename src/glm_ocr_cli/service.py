import httpx
from glm_ocr_cli.config import (
    HEALTH_URL,
    HEALTH_TIMEOUT,
    PROPS_URL,
    SERVICE_NAME,
)


def is_healthy() -> bool:
    try:
        with httpx.Client() as client:
            response = client.get(HEALTH_URL, timeout=HEALTH_TIMEOUT)
            if response.status_code == 200:
                data = response.json()
                return data.get("status") == "ok"
    except Exception:
        return False
    return False


def is_model_ready() -> bool:
    try:
        with httpx.Client() as client:
            response = client.get(PROPS_URL, timeout=HEALTH_TIMEOUT)
            if response.status_code == 200:
                data = response.json()
                if data.get("role") == "router":
                    return True
                return not data.get("is_sleeping", False)
    except Exception:
        return False
    return False


def get_service_status() -> dict:
    health_status = is_healthy()
    model_ready = is_model_ready() if health_status else False
    return {
        "service": SERVICE_NAME,
        "healthy": health_status,
        "model_ready": model_ready,
    }


def ensure_service_running() -> None:
    if is_healthy() and is_model_ready():
        return
    raise RuntimeError(
        f"{SERVICE_NAME} is not running or model is not ready.\n"
        f"Please start it manually:\n"
        f"  sudo systemctl start {SERVICE_NAME}\n"
        f"Or check status:\n"
        f"  curl {HEALTH_URL}"
    )
