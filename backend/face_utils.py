import os
import cv2
import shutil
import numpy as np
from deepface import DeepFace

# -------------------------------------------------------------
#  Constants
# -------------------------------------------------------------
MODEL_NAME  = "ArcFace"        # Best accuracy; weights download on first run
THRESHOLD   = 0.45             # Cosine-similarity threshold (0-1, higher = stricter)
BATCH_SIZE  = 8                # Images processed before console update

# -------------------------------------------------------------
#  Helpers
# -------------------------------------------------------------
def cosine_similarity(vec1: list, vec2: list) -> float:
    """Return cosine similarity in [-1, 1] between two embedding vectors."""
    a = np.array(vec1, dtype=np.float32)
    b = np.array(vec2, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def get_query_embedding(query_path: str) -> list:
    """
    Extract the ArcFace embedding for the *first* face in the query image.
    Raises ValueError if no face is detected.
    """
    try:
        objs = DeepFace.represent(
            img_path=query_path,
            model_name=MODEL_NAME,
            enforce_detection=True,   # Must find a face in the query image
            detector_backend="opencv",
        )
        if not objs:
            raise ValueError("No face detected in the query image.")
        print(f"[INFO] Query face extracted | model={MODEL_NAME}, "
              f"embedding_dim={len(objs[0]['embedding'])}")
        return objs[0]["embedding"]
    except Exception as exc:
        # Strip non-ASCII chars from DeepFace's own error messages before re-raising
        safe_msg = str(exc).encode("ascii", "replace").decode("ascii")
        raise ValueError(f"Could not detect a face in the query image: {safe_msg}") from None


def _get_embeddings(img_path: str) -> list[dict]:
    """
    Return all face objects (with embeddings + facial_area) from an image.
    Returns [] if the image is unreadable or has no faces.
    """
    try:
        objs = DeepFace.represent(
            img_path=img_path,
            model_name=MODEL_NAME,
            enforce_detection=False,  # Don't crash on face-less images
            detector_backend="opencv",
        )
        # DeepFace returns a dummy all-zero embedding when no face is found
        valid = [o for o in objs if o.get("embedding") and any(o["embedding"])]
        return valid
    except Exception:
        return []


# -------------------------------------------------------------
#  Core API consumed by FastAPI (web upload workflow)
# -------------------------------------------------------------
def process_dataset_images(
    query_path: str,
    dataset_paths: list[str],
    output_dir: str,
) -> tuple[int, list[dict]]:
    """
    Compare the query face against every image in *dataset_paths*.

    Returns
    -------
    occurrence_count : int
        Number of dataset images that contain the query person.
    matched_images : list[dict]
        Each item: {"filename": str, "url": str, "faces": int, "best_score": float}
    """
    query_embedding = get_query_embedding(query_path)

    results        = []
    occurrence_count = 0
    total          = len(dataset_paths)

    for idx, db_path in enumerate(dataset_paths, 1):
        filename = os.path.basename(db_path)

        if idx % BATCH_SIZE == 0 or idx == total:
            print(f"[PROGRESS] {idx}/{total} images processed...")

        face_objects = _get_embeddings(db_path)
        if not face_objects:
            continue

        img_bgr    = cv2.imread(db_path)
        if img_bgr is None:
            continue

        match_found = False
        best_score  = 0.0
        boxes       = []

        for obj in face_objects:
            score = cosine_similarity(query_embedding, obj["embedding"])
            print(f"  [{filename}] similarity={score:.4f}")

            if score >= THRESHOLD:
                match_found = True
                best_score  = max(best_score, score)
                area = obj.get("facial_area", {})
                x, y, w, h = (
                    area.get("x", 0), area.get("y", 0),
                    area.get("w", 0), area.get("h", 0),
                )
                if w > 0 and h > 0:
                    boxes.append((x, y, w, h, score))

        if match_found:
            occurrence_count += 1
            print(f"  [MATCH] in {filename} (best={best_score:.4f})")

            # Draw coloured bounding boxes on the matched image
            for (x, y, w, h, score) in boxes:
                cv2.rectangle(img_bgr, (x, y), (x + w, y + h), (0, 220, 100), 3)
                label = f"Match {score:.2f}"
                cv2.putText(
                    img_bgr, label, (x, max(y - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 100), 2,
                )

            out_path = os.path.join(output_dir, filename)
            cv2.imwrite(out_path, img_bgr)

            results.append({
                "filename":   filename,
                "url":        f"/static/{filename}",
                "faces":      len(boxes),
                "best_score": round(best_score, 4),
            })

    print(f"\n[DONE] {occurrence_count} / {total} images matched.\n")
    return occurrence_count, results


# -------------------------------------------------------------
#  Standalone CLI function (process a folder on disk)
# -------------------------------------------------------------
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def process_folder(
    query_image_path: str,
    dataset_folder: str,
    output_folder: str = "output/matches",
) -> tuple[int, list[str]]:
    """
    Standalone function: compare *query_image_path* against every image
    in *dataset_folder* and copy matches to *output_folder*.

    Parameters
    ----------
    query_image_path : path to the target person's image
    dataset_folder   : path to folder with 1 000+ images
    output_folder    : destination folder for matched images (created if needed)

    Returns
    -------
    count            : int   – number of matched images
    matched_files    : list[str] – basenames of matched images
    """
    os.makedirs(output_folder, exist_ok=True)

    # --- collect dataset paths -------------------------------------------------
    dataset_paths = [
        os.path.join(dataset_folder, f)
        for f in os.listdir(dataset_folder)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXT
    ]
    if not dataset_paths:
        print("[WARNING] No supported images found in dataset folder.")
        return 0, []

    print(f"[INFO] Dataset: {len(dataset_paths)} images  |  "
          f"Output folder: {output_folder}")

    # --- extract query embedding (model loaded once here) ----------------------
    query_embedding = get_query_embedding(query_image_path)

    matched_files  = []
    total          = len(dataset_paths)

    for idx, db_path in enumerate(dataset_paths, 1):
        filename = os.path.basename(db_path)

        if idx % BATCH_SIZE == 0 or idx == total:
            print(f"[PROGRESS] {idx}/{total}...")

        face_objects = _get_embeddings(db_path)
        if not face_objects:
            continue

        match_found = False
        best_score  = 0.0

        for obj in face_objects:
            score = cosine_similarity(query_embedding, obj["embedding"])
            if score >= THRESHOLD:
                match_found = True
                best_score  = max(best_score, score)

        if match_found:
            print(f"  [MATCH]: {filename}  (score={best_score:.4f})")
            dst = os.path.join(output_folder, filename)
            shutil.copy2(db_path, dst)
            matched_files.append(filename)

    print(f"\n{'='*55}")
    print(f"  TOTAL OCCURRENCES : {len(matched_files)}/{total}")
    print(f"  MATCHED FILES     :")
    for f in matched_files:
        print(f"    - {f}")
    print(f"{'='*55}\n")

    return len(matched_files), matched_files


# -------------------------------------------------------------
#  Quick self-test (run this file directly)
# -------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python face_utils.py <query_image> <dataset_folder> [output_folder]")
        sys.exit(1)

    q   = sys.argv[1]
    ds  = sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else "output/matches"

    count, files = process_folder(q, ds, out)
    print(f"Done. {count} images matched | saved to '{out}'")
