# chandra_retry_failed_pages.py
# Sakura — Layer 0: Document Intelligence
# Chandra OCR 2 — Retry Failed Pages
#
# Companion to Chandra_pipeline.py.
#
# When to run this:
#   After Chandra_pipeline.py completes, if any pages have empty markdown
#   or error flags in raw_extraction.json.
#
#   The main pipeline already retries MAX_RETRIES times per page.
#   This script is for a second pass after the full document has been processed —
#   useful when transient failures (memory pressure, model loading hiccups)
#   caused sporadic empty pages.
#
# Strategy:
#   1. Scans output/ for all document directories
#   2. Reads each raw_extraction.json
#   3. Identifies pages with empty markdown or error=True
#   4. Re-runs Chandra OCR on those specific pages using the saved page images
#   5. Slots results back at the correct page_number index
#   6. Overwrites raw_extraction.json in place & regenerates .md/.html
#
# Usage:
#   python Chandra_retry.py                      # Retry all documents
#   python Chandra_retry.py --doc dixon51        # Retry specific document
#
# Pipeline position:
#   Chandra_pipeline.py → output/<doc>/raw_extraction.json
#   Chandra_retry.py    → output/<doc>/raw_extraction.json (updated)

from pathlib import Path
from datetime import datetime, timezone
import json
import gc
import time
import sys
import argparse

# ── Config ────────────────────────────────────────────────────────────────────

OUTPUT_DIR           = Path(__file__).resolve().parent.parent / "output"
PROMPT_TYPE          = "ocr_layout"
INCLUDE_IMAGES       = True
INCLUDE_HEADERS_FOOTERS = False

# Exponential backoff delays (seconds) — 2, 4, 8, 16, 32
BACKOFF_DELAYS       = [2, 4, 8, 16, 32]


# ── Utilities ─────────────────────────────────────────────────────────────────

def find_failed_pages(results: list) -> list:
    """
    Returns list of result entries where markdown is empty or error is True.
    These are the pages that need retrying.
    """
    failed = []
    for entry in results:
        is_empty = not entry.get("markdown", "").strip()
        has_error = entry.get("error", False)
        if is_empty or has_error:
            failed.append(entry)
    return failed


def serialize_chunks(chunks: dict) -> dict:
    """Convert chunks dict to JSON-serializable format."""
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
    """Convert extracted images dict to metadata for JSON storage."""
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


def find_document_dirs(output_dir: Path, doc_filter: str = None) -> list[Path]:
    """Find all document output directories (those containing raw_extraction.json)."""
    dirs = []
    for path in sorted(output_dir.iterdir()):
        if path.is_dir() and (path / "raw_extraction.json").exists():
            if doc_filter is None or doc_filter.lower() in path.name.lower():
                dirs.append(path)
    return dirs


# ── Model Loader ──────────────────────────────────────────────────────────────

def load_pipeline():
    """Load Chandra OCR 2 using InferenceManager with HF backend."""
    from chandra.model import InferenceManager

    print("[RETRY] Loading Chandra OCR 2 (HuggingFace backend)...")
    manager = InferenceManager(method="hf")

    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[RETRY] GPU: {gpu_name}")
    except Exception:
        pass

    print("[RETRY] Model ready.")
    return manager


def run_ocr_on_image(manager, image) -> dict:
    """Run Chandra OCR on a single image. Returns a result dict."""
    from chandra.model.schema import BatchInputItem

    batch = [BatchInputItem(image=image, prompt_type=PROMPT_TYPE)]
    results = manager.generate(
        batch,
        include_images=INCLUDE_IMAGES,
        include_headers_footers=INCLUDE_HEADERS_FOOTERS,
    )
    result = results[0]

    return {
        "markdown": result.markdown or "",
        "html": result.html or "",
        "chunks": serialize_chunks(result.chunks),
        "page_box": result.page_box,
        "token_count": result.token_count,
        "images_meta": serialize_images_metadata(result.images),
        "word_count": len(result.markdown.split()) if result.markdown else 0,
        "error": result.error,
        "_extracted_images": result.images,
    }


# ── Retry Logic ───────────────────────────────────────────────────────────────

def retry_document(manager, doc_dir: Path) -> dict:
    """
    Retry all failed/empty pages for a single document directory.
    Returns a summary dict.
    """
    doc_name = doc_dir.name
    raw_path = doc_dir / "raw_extraction.json"
    page_images_dir = doc_dir / "page_images"
    extracted_images_dir = doc_dir / "extracted_images"
    extracted_images_dir.mkdir(exist_ok=True)

    print(f"\n{'─' * 60}")
    print(f"[RETRY] Document: {doc_name}")
    print(f"{'─' * 60}")

    # Load existing results
    results = json.loads(raw_path.read_text(encoding="utf-8"))
    print(f"[RETRY] Loaded {len(results)} pages from raw_extraction.json")

    # Identify failed pages
    failed = find_failed_pages(results)
    if not failed:
        print("[RETRY] No failed or empty pages found. Nothing to retry.")
        return {
            "document": doc_name,
            "pages_retried": 0,
            "recovered": 0,
            "still_failed": 0,
        }

    failed_page_nums = [f["page_number"] for f in failed]
    print(f"[RETRY] {len(failed)} pages to retry: {failed_page_nums}")

    # Build page_number → result index lookup
    index_map = {entry["page_number"]: i for i, entry in enumerate(results)}

    # Retry each failed page
    recovered_count = 0
    still_failed = 0

    for entry in failed:
        page_num = entry["page_number"]
        print(f"\n[RETRY] Page {page_num}...")

        # Find the page image
        img_path = page_images_dir / f"page_{page_num:03d}.png"
        if not img_path.exists():
            print(f"[RETRY]   ✗ Image not found: {img_path}")
            still_failed += 1
            continue

        # Load the image
        from PIL import Image
        image = Image.open(img_path).convert("RGB")

        # Try with exponential backoff
        success = False
        for attempt, delay in enumerate(BACKOFF_DELAYS, 1):
            print(f"[RETRY]   Attempt {attempt}/{len(BACKOFF_DELAYS)}...")
            page_start = time.time()

            try:
                result = run_ocr_on_image(manager, image)
                elapsed = time.time() - page_start

                if result["markdown"].strip():
                    print(f"[RETRY]   ✓ Recovered {result['word_count']} words ({elapsed:.1f}s)")
                    recovered_count += 1
                    success = True

                    # Save any extracted images
                    extracted = result.pop("_extracted_images", {})
                    if extracted:
                        for img_key, img_obj in extracted.items():
                            if hasattr(img_obj, "save"):
                                ext_path = extracted_images_dir / f"img_{page_num:03d}_{img_key}.png"
                                try:
                                    img_obj.save(str(ext_path), format="PNG")
                                except Exception:
                                    pass

                    # Update result at correct index
                    idx = index_map.get(page_num)
                    if idx is not None:
                        result.pop("_extracted_images", None)
                        result["page_number"] = page_num
                        result["image_path"] = f"page_images/page_{page_num:03d}.png"
                        result["processing_time_s"] = round(elapsed, 2)
                        result["error"] = False
                        results[idx] = result
                    break
                else:
                    print(f"[RETRY]   Empty — waiting {delay}s before next attempt...")
                    time.sleep(delay)

            except Exception as exc:
                print(f"[RETRY]   ✗ Attempt {attempt} error: {exc}")
                time.sleep(delay)

            finally:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                except Exception:
                    pass

        if not success:
            still_failed += 1
            idx = index_map.get(page_num)
            if idx is not None:
                results[idx]["error"] = True
                results[idx]["_retry_note"] = (
                    f"All {len(BACKOFF_DELAYS)} retry attempts failed. "
                    f"Page may be blank or image may be unreadable."
                )
            print(f"[RETRY]   ✗ Page {page_num} — all retries exhausted")

    # Sort and save updated results
    results_sorted = sorted(results, key=lambda r: r["page_number"])

    # Remove raw field if present (keep file size down)
    for r in results_sorted:
        r.pop("raw", None)
        r.pop("_extracted_images", None)

    raw_path.write_text(
        json.dumps(results_sorted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Regenerate concatenated markdown
    md_parts = []
    for r in results_sorted:
        if r.get("markdown", "").strip():
            md_parts.append(f"<!-- Page {r['page_number']} -->\n\n{r['markdown']}")
        else:
            md_parts.append(f"<!-- Page {r['page_number']} — empty -->\n")

    md_path = doc_dir / f"{doc_name}.md"
    md_path.write_text("\n\n---\n\n".join(md_parts), encoding="utf-8")

    # Regenerate concatenated HTML
    html_parts = []
    for r in results_sorted:
        if r.get("html", "").strip():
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
    <title>{doc_name} — Chandra OCR 2 (Retried)</title>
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
<p><em>Extracted with Chandra OCR 2 (with retries)</em></p>
{"".join(html_parts)}
</body>
</html>"""

    html_path = doc_dir / f"{doc_name}.html"
    html_path.write_text(html_content, encoding="utf-8")

    # Summary
    print(f"\n[RETRY] ── {doc_name} ──")
    print(f"  Pages retried:  {len(failed)}")
    print(f"  Recovered:      {recovered_count}")
    print(f"  Still empty:    {still_failed}")

    if still_failed > 0:
        remaining_empty = [
            r["page_number"] for r in results_sorted
            if not r.get("markdown", "").strip()
        ]
        print(f"  Empty pages:    {remaining_empty}")
        print(f"  These may be blank pages, pure image pages, or unreadable scans.")

    return {
        "document": doc_name,
        "pages_retried": len(failed),
        "recovered": recovered_count,
        "still_failed": still_failed,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chandra OCR 2 — Retry Failed Pages")
    parser.add_argument("--doc", type=str, default=None,
                        help="Filter to a specific document name (partial match)")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR),
                        help="Output directory to scan")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    run_start = datetime.now(timezone.utc)

    print("=" * 60)
    print("[RETRY] Chandra OCR 2 — Retry Failed Pages")
    print(f"[RETRY] Scanning: {output_dir}")
    if args.doc:
        print(f"[RETRY] Filter:   {args.doc}")
    print("=" * 60)

    # Find document directories
    doc_dirs = find_document_dirs(output_dir, doc_filter=args.doc)
    if not doc_dirs:
        print("[RETRY] No document output directories found.")
        return

    print(f"[RETRY] Found {len(doc_dirs)} document(s) to check")

    # Load model
    manager = load_pipeline()

    # Retry each document
    all_summaries = []
    for doc_dir in doc_dirs:
        try:
            summary = retry_document(manager, doc_dir)
            all_summaries.append(summary)
        except Exception as exc:
            print(f"\n[RETRY] ✗ ERROR processing {doc_dir.name}: {exc}")
            import traceback
            traceback.print_exc()

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Final summary
    duration = (datetime.now(timezone.utc) - run_start).total_seconds()
    total_retried = sum(s["pages_retried"] for s in all_summaries)
    total_recovered = sum(s["recovered"] for s in all_summaries)
    total_still_failed = sum(s["still_failed"] for s in all_summaries)

    print(f"\n{'=' * 60}")
    print(f"[RETRY] Complete.")
    print(f"  Documents checked: {len(all_summaries)}")
    print(f"  Pages retried:     {total_retried}")
    print(f"  Recovered:         {total_recovered}")
    print(f"  Still empty:       {total_still_failed}")
    print(f"  Duration:          {duration:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()