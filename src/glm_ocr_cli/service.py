import json
import re

import httpx
from glm_ocr_cli.config import (
    HEALTH_URL,
    HEALTH_TIMEOUT,
    PROPS_URL,
    SERVICE_NAME,
)


def _parse_json_safe(text: str) -> dict | None:
    """Parse JSON that may contain raw control characters (e.g. chat templates)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Replace control characters (except structural whitespace) and retry
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def _local_client(**kwargs) -> httpx.Client:
    return httpx.Client(trust_env=False, **kwargs)


def is_healthy() -> bool:
    try:
        with _local_client() as client:
            response = client.get(HEALTH_URL, timeout=HEALTH_TIMEOUT)
            if response.status_code == 200:
                data = response.json()
                return data.get("status") == "ok"
    except Exception:
        return False
    return False


def is_model_ready() -> bool:
    try:
        with _local_client() as client:
            response = client.get(PROPS_URL, timeout=HEALTH_TIMEOUT)
            if response.status_code == 200:
                data = _parse_json_safe(response.text)
                if data is None:
                    return False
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
