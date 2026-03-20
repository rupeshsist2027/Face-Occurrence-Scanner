import os
import shutil
import uuid
from typing import List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from face_utils import process_dataset_images

# ─────────────────────────────────────────────────────────────
#  App Setup
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Person Occurrence Counter",
    description="Upload a query image and a dataset; get back occurrence counts with matched thumbnails.",
    version="2.0.0",
)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR  = os.path.join(BASE_DIR, "uploads")
STATIC_DIR  = os.path.join(BASE_DIR, "static")
MATCHES_DIR = os.path.join(STATIC_DIR, "matches")   # extracted matched files

for d in (UPLOAD_DIR, STATIC_DIR, MATCHES_DIR):
    os.makedirs(d, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


# ─────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_frontend(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/health")
def health_check():
    return {"status": "ok", "model": "ArcFace", "version": "2.0.0"}


@app.post("/api/process")
async def process_form(
    query_image: UploadFile = File(...),
    dataset_images: List[UploadFile] = File(...),
):
    """
    1. Save uploads to a temp session folder.
    2. Run ArcFace face-matching via face_utils.process_dataset_images().
    3. Return occurrence count + list of matched image metadata.
    """
    session_id  = uuid.uuid4().hex
    session_dir = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    try:
        # ── Save query image ────────────────────────────────────────────────
        q_safe     = _safe_name(query_image.filename) or "query.jpg"
        query_path = os.path.join(session_dir, f"query_{q_safe}")
        _save_upload(query_image, query_path)

        # ── Save dataset images ─────────────────────────────────────────────
        dataset_paths: List[str] = []
        for img in dataset_images:
            i_safe   = _safe_name(img.filename) or "image.jpg"
            img_path = os.path.join(session_dir, f"{uuid.uuid4().hex}_{i_safe}")
            _save_upload(img, img_path)
            dataset_paths.append(img_path)

        # ── Run ArcFace matching ────────────────────────────────────────────
        occurrence_count, matched_images = process_dataset_images(
            query_path, dataset_paths, STATIC_DIR
        )

        return {
            "occurrence_count": occurrence_count,
            "total_dataset":    len(dataset_paths),
            "matched_images":   matched_images,
        }

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        # Clean up session upload folder to save disk space
        shutil.rmtree(session_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
#  Utility helpers
# ─────────────────────────────────────────────────────────────
def _safe_name(filename: str | None) -> str:
    """Strip path separators and non-ASCII chars from an upload filename."""
    if not filename:
        return ""
    return os.path.basename(filename).encode("ascii", "ignore").decode("ascii")


def _save_upload(upload: UploadFile, dest: str) -> None:
    """Stream an UploadFile to *dest*."""
    with open(dest, "wb") as fh:
        shutil.copyfileobj(upload.file, fh)
