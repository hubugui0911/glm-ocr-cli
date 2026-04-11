import httpx
import subprocess
import time
from glm_ocr_cli.config import (
    HEALTH_URL,
    HEALTH_TIMEOUT,
    HEALTH_POLL_INTERVAL,
    HEALTH_POLL_MAX_WAIT,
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


def wait_for_healthy(progress_callback=None) -> bool:
    start_time = time.monotonic()
    while time.monotonic() - start_time < HEALTH_POLL_MAX_WAIT:
        if is_healthy() and is_model_ready():
            return True
        elapsed = time.monotonic() - start_time
        if progress_callback is not None:
            progress_callback(elapsed)
        time.sleep(HEALTH_POLL_INTERVAL)
    return False


def start_service(progress_callback=None) -> bool:
    result = subprocess.run(
        ["systemctl", "--user", "start", SERVICE_NAME],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return wait_for_healthy(progress_callback=progress_callback)


def stop_service() -> None:
    result = subprocess.run(
        ["systemctl", "--user", "stop", SERVICE_NAME],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def get_service_status() -> dict:
    result = subprocess.run(
        ["systemctl", "--user", "is-active", SERVICE_NAME],
        capture_output=True,
        text=True,
    )
    active_status = result.stdout.strip() == "active"
    health_status = is_healthy()
    return {"active": active_status, "healthy": health_status, "service": SERVICE_NAME}


def ensure_service_running(progress_callback=None) -> bool:
    if is_healthy() and is_model_ready():
        return True
    return start_service(progress_callback=progress_callback)
