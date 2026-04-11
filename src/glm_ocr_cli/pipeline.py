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


def discover_files(input_path: Path) -> list[Path]:
    """Discover processable files from a path (file or directory).

    If input_path is a file, returns [input_path].
    If input_path is a directory, recursively finds all files
    with extensions in SUPPORTED_EXTENSIONS, sorted for determinism.

    Returns:
        list[Path]: Sorted list of processable file paths. Empty if none found.
    """
    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        files = [
            f
            for f in input_path.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return sorted(files, key=str)

    return []


def run_ocr(input_path: Path, progress_callback=None) -> dict:
    from glm_ocr_cli.batch_pipeline import run_ocr as batch_run_ocr

    return batch_run_ocr(input_path, progress_callback=progress_callback)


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

    def _on_service_wait(elapsed: float) -> None:
        if progress_callback is None:
            return
        progress_callback(stage="service_wait", current=int(elapsed), total=0)

    if not ensure_service_running(progress_callback=_on_service_wait):
        raise RuntimeError("Failed to start OCR service")
    result = run_ocr(input_path, progress_callback=progress_callback)
    written = write_output(input_path, result, fmt)
    elapsed = time.monotonic() - t0
    return {
        "files": written,
        "elapsed": elapsed,
        "input": input_path,
        "failures": result.get("failures", []),
    }


def process_batch(
    files: list[Path],
    fmt: str = "md",
    progress_callback=None,
) -> dict:
    """Process multiple files serially with error isolation.

    Args:
        files: List of file paths to process.
        fmt: Output format ("md", "json", or "all").
        progress_callback: Optional callback(stage, current, total, filename="").
            stage="batch_file": current=file_index (1-based), total=len(files), filename=file path

    Returns:
        {
            "total": int,
            "succeeded": int,
            "failed": int,
            "results": list[dict],
            "failures": list[dict],
            "files": list[Path],
            "elapsed": float,
        }
    """
    if not files:
        return {
            "total": 0,
            "succeeded": 0,
            "failed": 0,
            "results": [],
            "failures": [],
            "files": [],
            "elapsed": 0.0,
        }

    t0 = time.monotonic()
    total = len(files)
    succeeded = 0
    failed = 0
    attempted = 0
    interrupted = False
    results = []
    failures = []
    written_files = []

    def _on_service_wait(elapsed: float) -> None:
        if progress_callback is not None:
            progress_callback("service_wait", int(elapsed), 0)

    if not ensure_service_running(progress_callback=_on_service_wait):
        raise RuntimeError("Failed to start OCR service")

    for i, f in enumerate(files, start=1):
        attempted += 1
        if progress_callback is not None:
            progress_callback("batch_file", i, total, str(f))
        try:
            result = process(f, fmt, progress_callback)
            results.append(result)
            written_files.extend(result.get("files", []))
            succeeded += 1
        except KeyboardInterrupt:
            interrupted = True
            break
        except Exception as e:
            failures.append({"file": str(f), "error": str(e)})
            failed += 1

    elapsed = time.monotonic() - t0

    return {
        "total": attempted if interrupted else total,
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
        "failures": failures,
        "files": written_files,
        "elapsed": elapsed,
    }
