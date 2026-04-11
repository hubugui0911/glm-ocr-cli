from pathlib import Path

from glm_ocr_cli.config import SUPPORTED_EXTENSIONS, GLMOCR_KWARGS
from glm_ocr_cli.service import ensure_service_running
import time


def validate_input(path: Path) -> Path:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format: {path.suffix}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return path


def run_ocr(input_path: Path) -> dict:
    from glm_ocr_cli.batch_pipeline import run_ocr as batch_run_ocr

    return batch_run_ocr(input_path)


def write_output(input_path: Path, result: dict, fmt: str) -> list[Path]:
    written = []
    if fmt == "md" or fmt == "all":
        (input_path.parent / f"{input_path.stem}.md").write_text(
            result["markdown"], encoding="utf-8"
        )
        written.append(input_path.parent / f"{input_path.stem}.md")
    if fmt == "json" or fmt == "all":
        import json

        (input_path.parent / f"{input_path.stem}.json").write_text(
            json.dumps(result["json"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        written.append(input_path.parent / f"{input_path.stem}.json")
    return written


def process(input_path: Path, fmt: str = "md", progress_callback=None) -> dict:
    t0 = time.monotonic()
    input_path = validate_input(input_path)
    if not ensure_service_running(progress_callback=progress_callback):
        raise RuntimeError("Failed to start OCR service")
    result = run_ocr(input_path)
    written = write_output(input_path, result, fmt)
    elapsed = time.monotonic() - t0
    return {"files": written, "elapsed": elapsed, "input": input_path}
