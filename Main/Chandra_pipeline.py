# chandra_ocr_pipeline.py
# Sakura — Layer 0: Document Intelligence
# Chandra OCR 2 — Full Extraction Pipeline
#
# Processes all documents (PDF, PNG, JPG, etc.) from an input directory
# and extracts structured text with layout information using Chandra OCR 2.
#
# Uses the official chandra-ocr SDK with the HuggingFace (local) backend.
# Optimized for NVIDIA A100 40GB — processes pages one-by-one to stay
# within VRAM limits.
#
# Output per document:
#   <doc_name>/
#     ├── <doc_name>.md              — Full markdown output (all pages concatenated)
#     ├── <doc_name>.html            — Full HTML output (all pages concatenated)
#     ├── <doc_name>_metadata.json   — Pipeline metadata (timing, page count, etc.)
#     ├── raw_extraction.json        — Per-page structured data (markdown, html, chunks, etc.)
#     ├── page_images/               — Rendered page images (from PDF)
#     │   ├── page_001.png
#     │   └── ...
#     └── extracted_images/          — Images extracted FROM the document
#         ├── img_001_001.png
#         └── ...
#
# Usage:
#   python Chandra_pipeline.py
#
# Pipeline position:
#   Chandra_pipeline.py → output/<doc>/raw_extraction.json
#   Chandra_retry.py    → output/<doc>/raw_extraction.json (updated)

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict
import json
import time
import gc
import sys
import traceback


# ── Config ────────────────────────────────────────────────────────────────────

INPUT_DIR           = Path(__file__).resolve().parent.parent / "TestDocs"
OUTPUT_DIR          = Path(__file__).resolve().parent.parent / "output"
PROMPT_TYPE         = "ocr_layout"               # Primary prompt — full page layout extraction
MAX_RETRIES         = 3                           # Per-page retry count
RETRY_DELAYS        = [2, 4, 8]                   # Exponential backoff (seconds)
INCLUDE_IMAGES      = True                        # Extract images from documents
INCLUDE_HEADERS_FOOTERS = False                   # Exclude headers/footers by default
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}


# ── Utilities ─────────────────────────────────────────────────────────────────

def discover_documents(input_dir: Path) -> list[Path]:
    """Find all supported documents in the input directory."""
    docs = []
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(path)
    return docs


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_page_image(image, output_path: Path) -> None:
    """Save a PIL Image as PNG."""
    image.save(str(output_path), format="PNG")


def serialize_chunks(chunks: dict) -> dict:
    """
    Convert chunks dict to JSON-serializable format.
    Handles any PIL Image or non-serializable objects.
    """
    if chunks is None:
        return {}

    def _convert(obj):
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_convert(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    return _convert(chunks)


def serialize_images_metadata(images: dict) -> dict:
    """
    Convert extracted images dict to metadata (save actual images separately).
    Returns a dict of image_id → {width, height, format} for JSON storage.
    """
    if images is None:
        return {}

    meta = {}
    for key, img in images.items():
        if hasattr(img, "size"):
            meta[str(key)] = {
                "width": img.size[0],
                "height": img.size[1],
                "format": getattr(img, "format", "PNG") or "PNG",
            }
        else:
            meta[str(key)] = {"info": str(type(img))}
    return meta


# ── Model Loading ─────────────────────────────────────────────────────────────

def load_pipeline():
    """
    Load Chandra OCR 2 using the official InferenceManager with HF backend.
    This handles model loading, processor setup, and device placement.
    """
    from chandra.model import InferenceManager

    print("[PIPELINE] Loading Chandra OCR 2 (HuggingFace backend)...")
    print("[PIPELINE] This will download the model on first run (~10 GB)")

    manager = InferenceManager(method="hf")

    # Log device info
    try:
        import torch
        # BYPASS CUDNN: Prevents CUDNN_STATUS_NOT_INITIALIZED crashes on older drivers (like 535) 
        # when running bleeding-edge PyTorch 2.5+. Forces PyTorch to use generic CUDA kernels instead.
        torch.backends.cudnn.enabled = False
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            print(f"[PIPELINE] GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        else:
            print("[PIPELINE] WARNING: No CUDA GPU detected — running on CPU will be very slow")
    except Exception:
        pass

    print("[PIPELINE] Model loaded and ready.")
    return manager


# ── Document Processing ──────────────────────────────────────────────────────

def load_document_pages(filepath: Path) -> list:
    """
    Load a document and convert to page images using Chandra's input module.
    Returns a list of PIL Images (one per page).
    """
    from chandra.input import load_file

    config = {}  # No page range filter — process all pages
    images = load_file(str(filepath), config)
    return images


def process_single_page(
    manager,
    image,
    page_num: int,
    max_retries: int = MAX_RETRIES,
) -> dict:
    """
    Run Chandra OCR on a single page image with retry logic.

    Returns a dict with:
        page_number, markdown, html, chunks, raw, page_box,
        token_count, images_meta, error, processing_time_s
    """
    from chandra.model.schema import BatchInputItem

    batch = [BatchInputItem(image=image, prompt_type=PROMPT_TYPE)]

    for attempt in range(1, max_retries + 1):
        page_start = time.time()
        try:
            results = manager.generate(
                batch,
                include_images=INCLUDE_IMAGES,
                include_headers_footers=INCLUDE_HEADERS_FOOTERS,
            )
            result = results[0]
            elapsed = time.time() - page_start

            # Check if we got meaningful output
            if result.error:
                raise RuntimeError("Model returned error flag")

            has_content = bool(result.markdown and result.markdown.strip())

            if has_content or attempt == max_retries:
                word_count = len(result.markdown.split()) if result.markdown else 0
                status = "✓" if has_content else "⚠ empty"
                print(
                    f"[PIPELINE]   Page {page_num:3d} — {status} "
                    f"({word_count} words, {result.token_count} tokens, {elapsed:.1f}s)"
                )
                return {
                    "page_number": page_num,
                    "markdown": result.markdown or "",
                    "html": result.html or "",
                    "chunks": serialize_chunks(result.chunks),
                    "raw": result.raw or "",
                    "page_box": result.page_box,
                    "token_count": result.token_count,
                    "images_meta": serialize_images_metadata(result.images),
                    "word_count": word_count,
                    "processing_time_s": round(elapsed, 2),
                    "error": False,
                    "_extracted_images": result.images,  # Transient — not saved to JSON
                }

            # Empty result but retries remain
            delay = RETRY_DELAYS[attempt - 1] if attempt <= len(RETRY_DELAYS) else RETRY_DELAYS[-1]
            print(
                f"[PIPELINE]   Page {page_num:3d} — empty on attempt {attempt}/{max_retries}, "
                f"retrying in {delay}s..."
            )
            time.sleep(delay)

        except Exception as exc:
            elapsed = time.time() - page_start
            delay = RETRY_DELAYS[attempt - 1] if attempt <= len(RETRY_DELAYS) else RETRY_DELAYS[-1]

            if attempt < max_retries:
                print(
                    f"[PIPELINE]   Page {page_num:3d} — error on attempt {attempt}/{max_retries}: "
                    f"{exc}, retrying in {delay}s..."
                )
                time.sleep(delay)
            else:
                print(
                    f"[PIPELINE]   Page {page_num:3d} — ✗ FAILED after {max_retries} attempts: {exc}"
                )
                return {
                    "page_number": page_num,
                    "markdown": "",
                    "html": "",
                    "chunks": {},
                    "raw": "",
                    "page_box": [0, 0, image.width, image.height],
                    "token_count": 0,
                    "images_meta": {},
                    "word_count": 0,
                    "processing_time_s": round(elapsed, 2),
                    "error": True,
                    "_error_detail": str(exc),
                    "_extracted_images": {},
                }

        finally:
            # Free VRAM between retries
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            except Exception:
                pass

    # Should never reach here, but safety fallback
    return {
        "page_number": page_num,
        "markdown": "",
        "html": "",
        "chunks": {},
        "raw": "",
        "page_box": [0, 0, image.width, image.height],
        "token_count": 0,
        "images_meta": {},
        "word_count": 0,
        "processing_time_s": 0,
        "error": True,
        "_error_detail": "unexpected_fallthrough",
        "_extracted_images": {},
    }


def process_document(manager, filepath: Path, output_dir: Path) -> dict:
    """
    Process a single document end-to-end:
    1. Load pages as images
    2. Run OCR on each page
    3. Save all outputs (markdown, html, json, images)
    4. Return summary stats
    """
    doc_name = filepath.stem
    doc_out = ensure_dir(output_dir / doc_name)
    page_images_dir = ensure_dir(doc_out / "page_images")
    extracted_images_dir = ensure_dir(doc_out / "extracted_images")

    doc_start = time.time()
    print(f"\n{'═' * 70}")
    print(f"[PIPELINE] Processing: {filepath.name}")
    print(f"[PIPELINE] Output:     {doc_out}")
    print(f"{'═' * 70}")

    # ── Step 1: Load document pages ──────────────────────────────────
    print("[PIPELINE] Loading document pages...")
    try:
        page_images = load_document_pages(filepath)
    except Exception as exc:
        print(f"[PIPELINE] ✗ Failed to load document: {exc}")
        traceback.print_exc()
        return {
            "document": filepath.name,
            "status": "load_failed",
            "error": str(exc),
            "pages_total": 0,
            "pages_success": 0,
            "pages_failed": 0,
            "duration_s": round(time.time() - doc_start, 2),
        }

    total_pages = len(page_images)
    print(f"[PIPELINE] Loaded {total_pages} pages")

    # ── Step 2: Save page images ─────────────────────────────────────
    print("[PIPELINE] Saving page images...")
    for i, img in enumerate(page_images, 1):
        img_path = page_images_dir / f"page_{i:03d}.png"
        save_page_image(img, img_path)

    # ── Step 3: OCR each page ────────────────────────────────────────
    print(f"[PIPELINE] Running OCR on {total_pages} pages...")
    all_results = []

    for i, page_image in enumerate(page_images, 1):
        result = process_single_page(manager, page_image, page_num=i)
        result["image_path"] = f"page_images/page_{i:03d}.png"

        # Save extracted images for this page
        extracted = result.pop("_extracted_images", {})
        if extracted:
            for img_key, img_obj in extracted.items():
                if hasattr(img_obj, "save"):
                    ext_img_path = extracted_images_dir / f"img_{i:03d}_{img_key}.png"
                    try:
                        img_obj.save(str(ext_img_path), format="PNG")
                    except Exception:
                        pass

        # Remove transient fields before storage
        result.pop("_error_detail", None)
        all_results.append(result)

    # ── Step 4: Save raw_extraction.json ─────────────────────────────
    raw_path = doc_out / "raw_extraction.json"
    # Don't save `raw` field in the main JSON to keep file sizes manageable
    results_for_json = []
    for r in all_results:
        r_copy = {k: v for k, v in r.items() if k != "raw"}
        results_for_json.append(r_copy)

    raw_path.write_text(
        json.dumps(results_for_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── Step 5: Save concatenated markdown ───────────────────────────
    md_parts = []
    for r in all_results:
        if r["markdown"].strip():
            md_parts.append(f"<!-- Page {r['page_number']} -->\n\n{r['markdown']}")
        else:
            md_parts.append(f"<!-- Page {r['page_number']} — empty -->\n")

    md_path = doc_out / f"{doc_name}.md"
    md_path.write_text(
        "\n\n---\n\n".join(md_parts),
        encoding="utf-8",
    )

    # ── Step 6: Save concatenated HTML ───────────────────────────────
    html_parts = []
    for r in all_results:
        if r["html"].strip():
            html_parts.append(
                f'<div class="page" data-page="{r["page_number"]}">\n{r["html"]}\n</div>'
            )
        else:
            html_parts.append(
                f'<div class="page page-empty" data-page="{r["page_number"]}"></div>'
            )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{doc_name} — Chandra OCR 2</title>
    <style>
        body {{ font-family: 'Inter', sans-serif; max-width: 900px; margin: 0 auto; padding: 2rem; }}
        .page {{ border-bottom: 2px solid #e0e0e0; padding: 1.5rem 0; margin-bottom: 1.5rem; }}
        .page-empty {{ color: #999; font-style: italic; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f5f5f5; }}
    </style>
</head>
<body>
<h1>{doc_name}</h1>
<p><em>Extracted with Chandra OCR 2</em></p>
{"".join(html_parts)}
</body>
</html>"""

    html_path = doc_out / f"{doc_name}.html"
    html_path.write_text(html_content, encoding="utf-8")

    # ── Step 7: Save metadata ────────────────────────────────────────
    duration = time.time() - doc_start
    pages_success = sum(1 for r in all_results if r["markdown"].strip())
    pages_failed = total_pages - pages_success
    total_words = sum(r["word_count"] for r in all_results)
    total_tokens = sum(r["token_count"] for r in all_results)

    metadata = {
        "document": filepath.name,
        "document_path": str(filepath),
        "output_directory": str(doc_out),
        "model": "datalab-to/chandra-ocr-2",
        "inference_method": "huggingface",
        "prompt_type": PROMPT_TYPE,
        "include_images": INCLUDE_IMAGES,
        "include_headers_footers": INCLUDE_HEADERS_FOOTERS,
        "pages_total": total_pages,
        "pages_success": pages_success,
        "pages_failed": pages_failed,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "duration_s": round(duration, 2),
        "pages_per_second": round(total_pages / duration, 2) if duration > 0 else 0,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "page_details": [
            {
                "page_number": r["page_number"],
                "word_count": r["word_count"],
                "token_count": r["token_count"],
                "processing_time_s": r["processing_time_s"],
                "has_content": bool(r["markdown"].strip()),
                "error": r.get("error", False),
            }
            for r in all_results
        ],
    }

    meta_path = doc_out / f"{doc_name}_metadata.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n[PIPELINE] ── {doc_name} Complete ──")
    print(f"  Pages:      {pages_success}/{total_pages} successful")
    print(f"  Words:      {total_words:,}")
    print(f"  Tokens:     {total_tokens:,}")
    print(f"  Duration:   {duration:.1f}s ({metadata['pages_per_second']:.2f} pages/sec)")
    print(f"  Output:     {doc_out}")

    return {
        "document": filepath.name,
        "status": "complete",
        "pages_total": total_pages,
        "pages_success": pages_success,
        "pages_failed": pages_failed,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "duration_s": round(duration, 2),
    }


# ── Main Pipeline ────────────────────────────────────────────────────────────

def run_pipeline(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """
    Main entry point: discover documents, load model, process each document.
    """
    pipeline_start = time.time()

    print("=" * 70)
    print("  Chandra OCR 2 — Document Extraction Pipeline")
    print("  Model:          datalab-to/chandra-ocr-2 (4B params)")
    print("  Backend:        HuggingFace (local inference)")
    print(f"  Input:          {input_dir}")
    print(f"  Output:         {output_dir}")
    print(f"  Prompt:         {PROMPT_TYPE}")
    print(f"  Images:         {'include' if INCLUDE_IMAGES else 'exclude'}")
    print(f"  Headers/Footer: {'include' if INCLUDE_HEADERS_FOOTERS else 'exclude'}")
    print("=" * 70)

    # ── Discover documents ───────────────────────────────────────────
    if not input_dir.exists():
        print(f"\n[PIPELINE] ERROR: Input directory not found: {input_dir}")
        print(f"[PIPELINE] Create it and add PDF/image files to process.")
        sys.exit(1)

    documents = discover_documents(input_dir)
    if not documents:
        print(f"\n[PIPELINE] No supported documents found in: {input_dir}")
        print(f"[PIPELINE] Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(0)

    print(f"\n[PIPELINE] Found {len(documents)} document(s):")
    for doc in documents:
        size_mb = doc.stat().st_size / (1024 * 1024)
        print(f"  • {doc.name} ({size_mb:.1f} MB)")

    ensure_dir(output_dir)

    # ── Load model ───────────────────────────────────────────────────
    print()
    manager = load_pipeline()

    # ── Process each document ────────────────────────────────────────
    all_summaries = []

    for doc_path in documents:
        try:
            summary = process_document(manager, doc_path, output_dir)
            all_summaries.append(summary)
        except Exception as exc:
            print(f"\n[PIPELINE] ✗ CRITICAL ERROR processing {doc_path.name}: {exc}")
            traceback.print_exc()
            all_summaries.append({
                "document": doc_path.name,
                "status": "critical_error",
                "error": str(exc),
                "pages_total": 0,
                "pages_success": 0,
                "pages_failed": 0,
                "duration_s": 0,
            })

        # Free memory between documents
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ── Pipeline summary ─────────────────────────────────────────────
    pipeline_duration = time.time() - pipeline_start

    print(f"\n\n{'═' * 70}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'═' * 70}")

    total_docs = len(all_summaries)
    success_docs = sum(1 for s in all_summaries if s.get("status") == "complete")
    total_pages = sum(s.get("pages_total", 0) for s in all_summaries)
    total_success_pages = sum(s.get("pages_success", 0) for s in all_summaries)
    total_words = sum(s.get("total_words", 0) for s in all_summaries)

    print(f"  Documents:    {success_docs}/{total_docs} completed")
    print(f"  Pages:        {total_success_pages}/{total_pages} successful")
    print(f"  Total words:  {total_words:,}")
    print(f"  Duration:     {pipeline_duration:.1f}s")
    print(f"  Throughput:   {total_pages / pipeline_duration:.2f} pages/sec" if pipeline_duration > 0 else "")
    print(f"  Output:       {output_dir}")
    print(f"{'═' * 70}")

    # Save pipeline log
    log = {
        "pipeline": "chandra_ocr_2",
        "model": "datalab-to/chandra-ocr-2",
        "inference_method": "huggingface",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "total_duration_s": round(pipeline_duration, 2),
        "documents_total": total_docs,
        "documents_success": success_docs,
        "pages_total": total_pages,
        "pages_success": total_success_pages,
        "total_words": total_words,
        "documents": all_summaries,
    }

    log_path = output_dir / "pipeline_log.json"
    log_path.write_text(
        json.dumps(log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[PIPELINE] Log saved to: {log_path}")

    # Error summary
    failed_docs = [s for s in all_summaries if s.get("status") != "complete"]
    if failed_docs:
        print(f"\n[PIPELINE] ⚠ {len(failed_docs)} document(s) had issues:")
        for s in failed_docs:
            print(f"  • {s['document']}: {s.get('error', s.get('status', 'unknown'))}")

    failed_page_docs = [s for s in all_summaries if s.get("pages_failed", 0) > 0]
    if failed_page_docs:
        print(f"\n[PIPELINE] ⚠ {len(failed_page_docs)} document(s) have empty/failed pages:")
        for s in failed_page_docs:
            print(f"  • {s['document']}: {s['pages_failed']} failed pages")
        print(f"  Run Chandra_retry.py to attempt recovery on these pages.")


if __name__ == "__main__":
    run_pipeline()
