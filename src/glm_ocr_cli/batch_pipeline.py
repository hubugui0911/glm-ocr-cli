# pyright: reportMissingImports=false
"""Chunked OCR pipeline: layout in chunks, recognition overlaps with layout.

Layout processes pages in chunks (e.g. 5 pages at a time). After each chunk,
regions are immediately submitted to VLM via a persistent ThreadPoolExecutor.
This overlaps layout computation with VLM recognition, while still batching
enough regions per chunk (~40 from 5 pages) to fill all 16 VLM slots.

Results are keyed by (page_idx, region.index) so order is preserved
regardless of completion order.
"""

from __future__ import annotations

import json as _json
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from glmocr.config import load_config
from glmocr.dataloader import PageLoader
from glmocr.ocr_client import OCRClient
from glmocr.postprocess import ResultFormatter
from glmocr.utils.image_utils import crop_image_region
from glmocr.utils.logging import get_logger

from glm_ocr_cli.config import GLMOCR_KWARGS

logger = get_logger(__name__)

# Pages per layout chunk — 5 pages ≈ 40 regions, enough to fill 16 VLM slots
LAYOUT_CHUNK_SIZE = 10


def _init_components() -> Tuple[PageLoader, Any, OCRClient, ResultFormatter]:
    """Initialise glmocr components from our config (no Pipeline object)."""
    overrides = {
        k: v for k, v in GLMOCR_KWARGS.items() if k != "config_path" and k != "mode"
    }
    config = load_config(
        path=GLMOCR_KWARGS.get("config_path"),
        **overrides,
    )

    page_loader = PageLoader(config.pipeline.page_loader)
    ocr_client = OCRClient(config.pipeline.ocr_api)

    from glmocr.layout import PPDocLayoutDetector

    if PPDocLayoutDetector is None:
        from glmocr.layout import _raise_layout_import_error

        _raise_layout_import_error()
    layout_detector = PPDocLayoutDetector(config.pipeline.layout)

    result_formatter = ResultFormatter(config.pipeline.result_formatter)

    return page_loader, layout_detector, ocr_client, result_formatter


def _crop_regions(
    pages: List[Any],
    page_indices: List[int],
    layout_results: List[List[Dict]],
) -> Tuple[List[Tuple[int, Any, Dict]], Dict[int, List[Dict]], Dict[tuple, Any]]:
    """Crop regions from layout results, separating VLM tasks from skip regions.

    Returns:
        vlm_tasks: [(page_idx, cropped_image, region_dict), ...]
        skip_results: {page_idx: [region_dict, ...]}
        cropped_images: {(page_idx, *bbox): PIL Image} for image-type skip regions
    """
    vlm_tasks: List[Tuple[int, Any, Dict]] = []
    skip_results: Dict[int, List[Dict]] = {}
    cropped_images: Dict[tuple, Any] = {}

    for i, page_idx in enumerate(page_indices):
        page_image = pages[page_idx]
        for region in layout_results[i]:
            task_type = region.get("task_type", "text")
            if task_type == "skip":
                region["content"] = None
                bbox = region.get("bbox_2d")
                try:
                    cropped = crop_image_region(page_image, bbox, None)
                    if bbox and cropped is not None:
                        cropped_images[(page_idx, *bbox)] = cropped
                except Exception:
                    pass
                skip_results.setdefault(page_idx, []).append(region)
            else:
                try:
                    cropped = crop_image_region(page_image, region["bbox_2d"], None)
                    if cropped is not None:
                        vlm_tasks.append((page_idx, cropped, region))
                    else:
                        region["content"] = ""
                        skip_results.setdefault(page_idx, []).append(region)
                except Exception as e:
                    logger.warning(
                        "Failed to crop region on page %d: %s",
                        page_idx,
                        e,
                    )
                    region["content"] = ""
                    skip_results.setdefault(page_idx, []).append(region)

    return vlm_tasks, skip_results, cropped_images


def _submit_vlm_tasks(
    executor: ThreadPoolExecutor,
    page_loader: PageLoader,
    ocr_client: OCRClient,
    tasks: List[Tuple[int, Any, Dict]],
    future_to_region: Dict[Future, Tuple[int, Dict]],
) -> int:
    """Submit VLM recognition tasks to the executor. Returns count submitted."""
    count = 0
    for page_idx, cropped, region in tasks:
        req = page_loader.build_request_from_image(cropped, region["task_type"])
        future = executor.submit(ocr_client.process, req)
        future_to_region[future] = (page_idx, region)
        count += 1
    return count


def run_ocr(
    input_path: Path,
    chunk_size: int = LAYOUT_CHUNK_SIZE,
    progress_callback=None,
) -> dict:
    """Chunked OCR pipeline: layout in chunks, recognition overlaps.

    Layout processes `chunk_size` pages at a time. After each chunk, cropped
    regions are immediately submitted to the VLM thread pool. This way layout
    and recognition overlap — while VLM processes chunk N's regions, layout
    is detecting chunk N+1.

    Args:
        input_path: Input PDF/image path.
        chunk_size: Number of pages per layout chunk.
        progress_callback: Optional callback with signature
            callback(stage: str, current: int, total: int).
    """
    page_loader, layout_detector, ocr_client, result_formatter = _init_components()

    # Suppress MuPDF C-level "No common ancestor in structure tree" warnings
    try:
        import fitz
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass

    try:
        layout_detector.start()
        ocr_client.start()
        logger.info("Chunked pipeline initialized (chunk_size=%d)", chunk_size)

        # Load all pages
        pages: List[Any] = []
        for page, _ in page_loader.iter_pages_with_unit_indices(str(input_path)):
            pages.append(page)
        num_pages = len(pages)
        logger.info("Loaded %d pages", num_pages)

        # Shared state
        results: Dict[int, List[Dict]] = {}
        all_cropped_images: Dict[tuple, Any] = {}
        future_to_region: Dict[Future, Tuple[int, Dict]] = {}
        total_vlm_tasks = 0
        failures: List[Dict[str, Any]] = []

        t_start = time.monotonic()

        with ThreadPoolExecutor(max_workers=32) as executor:
            # Process layout in chunks, submit recognition as we go
            for chunk_start in range(0, num_pages, chunk_size):
                chunk_end = min(chunk_start + chunk_size, num_pages)
                chunk_pages = pages[chunk_start:chunk_end]
                chunk_indices = list(range(chunk_start, chunk_end))

                # Layout detection for this chunk
                layout_results, _ = layout_detector.process(
                    chunk_pages,
                    save_visualization=False,
                    global_start_idx=0,
                    use_polygon=False,
                )

                # Crop and classify regions
                vlm_tasks, skip_results, cropped_images = _crop_regions(
                    pages,
                    chunk_indices,
                    layout_results,
                )

                # Merge skip results immediately
                for pi, regions in skip_results.items():
                    results.setdefault(pi, []).extend(regions)

                # Merge cropped images
                all_cropped_images.update(cropped_images)

                # Submit VLM tasks
                submitted = _submit_vlm_tasks(
                    executor,
                    page_loader,
                    ocr_client,
                    vlm_tasks,
                    future_to_region,
                )
                total_vlm_tasks += submitted
                logger.info(
                    "Chunk pages %d-%d: layout done, %d regions submitted (total %d)",
                    chunk_start,
                    chunk_end - 1,
                    submitted,
                    total_vlm_tasks,
                )
                if progress_callback is not None:
                    progress_callback(
                        stage="layout",
                        current=chunk_end,
                        total=num_pages,
                    )

            # All chunks submitted, collect results
            logger.info(
                "All %d VLM tasks submitted, collecting results...", total_vlm_tasks
            )
            t_collect = time.monotonic()
            completed_count = 0

            for future in as_completed(future_to_region):
                page_idx, region = future_to_region[future]
                try:
                    response, status_code = future.result()
                    if status_code == 200:
                        content = response["choices"][0]["message"]["content"]
                        region["content"] = content.strip() if content else ""
                    else:
                        logger.warning(
                            "Recognition failed for page %d: HTTP %s",
                            page_idx,
                            status_code,
                        )
                        region["content"] = None
                        failures.append(
                            {
                                "page": page_idx,
                                "region_index": region.get("index"),
                                "task_type": region.get("task_type", "text"),
                            }
                        )
                except Exception as e:
                    logger.warning("Recognition failed for page %d: %s", page_idx, e)
                    region["content"] = None
                    failures.append(
                        {
                            "page": page_idx,
                            "region_index": region.get("index"),
                            "task_type": region.get("task_type", "text"),
                        }
                    )

                results.setdefault(page_idx, []).append(region)
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(
                        stage="recognition",
                        current=completed_count,
                        total=total_vlm_tasks,
                    )

            logger.info(
                "VLM recognition: %d tasks collected in %.1fs",
                total_vlm_tasks,
                time.monotonic() - t_collect,
            )

        total_elapsed = time.monotonic() - t_start
        logger.info("Total pipeline: %.1fs", total_elapsed)

        # Format output
        grouped: List[List[Dict]] = []
        for page_idx in range(num_pages):
            page_results = results.get(page_idx, [])
            page_results.sort(key=lambda x: x.get("index", 0))
            grouped.append(page_results)

        json_result, markdown_result, _ = result_formatter.process(
            grouped,
            cropped_images=all_cropped_images,
        )
        if isinstance(json_result, str):
            json_result = _json.loads(json_result)

    finally:
        ocr_client.stop()
        layout_detector.stop()

    return {"markdown": markdown_result, "json": json_result, "failures": failures}
