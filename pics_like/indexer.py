"""
indexer.py — Photo scanning, CLIP embedding, EXIF extraction, thumbnail
             generation, and incremental database updates.

Public API
----------
    from pics_like.indexer import Indexer

    indexer = Indexer(library_dir="/path/to/photos", data_dir="~/.pics-like")
    for progress, total, current_file in indexer.run():
        print(f"{progress}/{total}  {current_file}")
"""

from __future__ import annotations

import io
import os
import struct
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional, Tuple

import numpy as np
import open_clip
import torch
from PIL import Image, ExifTags, UnidentifiedImageError

from pics_like.config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    SUPPORTED_EXTENSIONS,
    THUMBNAIL_DIR_NAME,
    THUMBNAIL_SIZE,
    FACE_DETECTION_MODEL,
    MIN_FACE_SIZE,
)
from pics_like.database import Database

# ---------------------------------------------------------------------------
# Lazy model loading (shared process-wide singleton)
# ---------------------------------------------------------------------------

_clip_model: Optional[object] = None
_clip_preprocess = None
_clip_tokenizer = None
_clip_device: str = "cpu"


def _get_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer, _clip_device
    if _clip_model is None:
        _clip_device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=_clip_device
        )
        _clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
        _clip_model.eval()
    return _clip_model, _clip_preprocess, _clip_tokenizer, _clip_device


# ---------------------------------------------------------------------------
# EXIF helpers
# ---------------------------------------------------------------------------

# Reverse-map tag names → numeric ids
_EXIF_TAG_NAMES = {v: k for k, v in ExifTags.TAGS.items()}
_GPS_TAG_NAMES  = {v: k for k, v in ExifTags.GPSTAGS.items()}


def _rational_to_float(value) -> Optional[float]:
    """Convert an EXIF IFDRational (or tuple numerator/denominator) to float."""
    try:
        return float(value)
    except (TypeError, ZeroDivisionError):
        return None


def _parse_gps_coord(coord, ref: str) -> Optional[float]:
    """Convert GPS DMS tuples + hemisphere reference to decimal degrees."""
    if coord is None:
        return None
    try:
        degrees    = _rational_to_float(coord[0])
        minutes    = _rational_to_float(coord[1])
        seconds    = _rational_to_float(coord[2])
        if None in (degrees, minutes, seconds):
            return None
        decimal = degrees + minutes / 60 + seconds / 3600
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except Exception:
        return None


def extract_exif(img: Image.Image) -> dict:
    """Return a dict with keys: date_taken, latitude, longitude, camera_make, camera_model."""
    result: dict = {
        "date_taken":   None,
        "latitude":     None,
        "longitude":    None,
        "camera_make":  None,
        "camera_model": None,
    }

    try:
        raw = img._getexif()
    except (AttributeError, Exception):
        return result

    if not raw:
        return result

    exif: dict = {ExifTags.TAGS.get(k, k): v for k, v in raw.items()}

    # Date taken
    for field in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
        if field in exif:
            try:
                result["date_taken"] = datetime.strptime(
                    exif[field], "%Y:%m:%d %H:%M:%S"
                ).isoformat()
                break
            except ValueError:
                pass

    # Camera
    result["camera_make"]  = exif.get("Make")
    result["camera_model"] = exif.get("Model")

    # GPS
    gps_info = exif.get("GPSInfo")
    if gps_info:
        gps: dict = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_info.items()}
        result["latitude"]  = _parse_gps_coord(gps.get("GPSLatitude"),  gps.get("GPSLatitudeRef",  "N"))
        result["longitude"] = _parse_gps_coord(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef", "E"))

    return result


# ---------------------------------------------------------------------------
# Thumbnail helper
# ---------------------------------------------------------------------------

def make_thumbnail(img: Image.Image, out_path: Path) -> None:
    """Create a JPEG thumbnail and write it to *out_path*."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = img.copy()
    thumb.thumbnail(THUMBNAIL_SIZE, Image.LANCZOS)
    thumb = thumb.convert("RGB")
    thumb.save(out_path, format="JPEG", quality=75, optimize=True)


# ---------------------------------------------------------------------------
# CLIP embedding
# ---------------------------------------------------------------------------

def compute_clip_embedding(img: Image.Image) -> np.ndarray:
    """Return a normalised float32 CLIP image embedding of shape (D,)."""
    model, preprocess, _, device = _get_clip()
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(tensor)
        features /= features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).cpu().numpy().astype(np.float32)


def compute_text_embedding(text: str) -> np.ndarray:
    """Return a normalised float32 CLIP text embedding of shape (D,)."""
    model, _, tokenizer, device = _get_clip()
    tokens = tokenizer([text]).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features /= features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Face detection (optional dependency guard)
# ---------------------------------------------------------------------------

def _detect_faces(img: Image.Image) -> list[tuple[np.ndarray, tuple]]:
    """Return a list of (encoding, bbox) pairs for every face found in *img*.

    Returns an empty list if face_recognition is not installed.
    """
    try:
        import face_recognition  # type: ignore
    except ImportError:
        return []

    rgb = np.array(img.convert("RGB"))
    locations = face_recognition.face_locations(rgb, model=FACE_DETECTION_MODEL)
    if not locations:
        return []

    # Discard faces that are too small to encode reliably
    locations = [
        loc for loc in locations
        if (loc[2] - loc[0]) >= MIN_FACE_SIZE and (loc[1] - loc[3]) >= MIN_FACE_SIZE
    ]
    if not locations:
        return []

    encodings = face_recognition.face_encodings(rgb, locations)
    return list(zip(encodings, locations))   # locations: (top, right, bottom, left)


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------

ProgressTuple = Tuple[int, int, str]   # (processed, total, current_path)


class Indexer:
    """Scan a photo library and maintain a SQLite index.

    Parameters
    ----------
    library_dir:
        Root folder that contains the user's photos (scanned recursively).
    data_dir:
        Directory where the database and thumbnails are stored.
    """

    def __init__(self, library_dir: str | Path, data_dir: str | Path) -> None:
        self.library_dir  = Path(library_dir).expanduser().resolve()
        self.data_dir     = Path(data_dir).expanduser()
        self.db_path      = self.data_dir / "index.db"
        self.thumb_dir    = self.data_dir / THUMBNAIL_DIR_NAME
        self.thumb_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _thumbnail_path(self, photo_path: Path) -> Path:
        """Derive a unique thumbnail path for a given source photo."""
        relative = photo_path.relative_to(self.library_dir)
        # Mirror the directory structure but with a .jpg extension
        thumb = self.thumb_dir / relative.with_suffix(".jpg")
        return thumb

    def _should_reindex(self, path: Path, db: Database) -> bool:
        """Return True if the photo is new or has been modified since last index."""
        row = db.get_photo_by_path(str(path))
        if row is None:
            return True
        current_mtime = path.stat().st_mtime
        return current_mtime > row["mtime"]

    def _scan_library(self) -> list[Path]:
        """Recursively find all supported image files in the library."""
        found = []
        for root, _, files in os.walk(self.library_dir):
            for fname in files:
                p = Path(root) / fname
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    found.append(p)
        return sorted(found)

    def _index_one(self, photo_path: Path, db: Database) -> None:
        """Index a single photo into the database."""
        stat = photo_path.stat()

        try:
            img = Image.open(photo_path)
            img.load()                         # force decode so errors surface here
        except (UnidentifiedImageError, Exception):
            return                             # skip corrupt / unreadable files

        # Correct orientation from EXIF before any processing
        try:
            img = _exif_transpose(img)
        except Exception:
            pass

        # ── EXIF ─────────────────────────────────────────────────────────
        exif = extract_exif(img)

        # ── Thumbnail ────────────────────────────────────────────────────
        thumb_path = self._thumbnail_path(photo_path)
        try:
            make_thumbnail(img, thumb_path)
        except Exception:
            thumb_path = None

        # ── CLIP embedding ───────────────────────────────────────────────
        try:
            clip_emb = compute_clip_embedding(img)
        except Exception:
            clip_emb = None

        # ── Upsert photo row ─────────────────────────────────────────────
        photo_id = db.upsert_photo(
            path           = str(photo_path),
            mtime          = stat.st_mtime,
            file_size      = stat.st_size,
            clip_embedding = clip_emb,
            thumbnail_path = str(thumb_path) if thumb_path else None,
            **exif,
        )

        # ── Faces ────────────────────────────────────────────────────────
        # Remove stale face rows before inserting fresh ones
        db.delete_faces_for_photo(photo_id)
        face_results = _detect_faces(img)
        for encoding, bbox in face_results:
            db.insert_face(photo_id=photo_id, encoding=encoding, bbox=bbox)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> Generator[ProgressTuple, None, None]:
        """Index the library incrementally, yielding progress tuples.

        Yields
        ------
        (processed: int, total: int, current_file: str)
            *processed* counts photos that have been handled in this run
            (either newly indexed or skipped as unchanged).
        """
        db = Database(self.db_path)
        db.connect()

        photos = self._scan_library()
        total  = len(photos)

        for i, photo_path in enumerate(photos, start=1):
            yield i, total, str(photo_path)

            with db:
                if self._should_reindex(photo_path, db):
                    self._index_one(photo_path, db)

        # Prune rows for files that no longer exist
        with db:
            all_paths = {r["path"] for r in db.all_photos()}
            existing  = {str(p) for p in photos}
            for stale in all_paths - existing:
                db.delete_photo(stale)

        db.close()


# ---------------------------------------------------------------------------
# Utility: EXIF-aware image rotation (replaces ImageOps.exif_transpose
# for Pillow versions that lack it)
# ---------------------------------------------------------------------------

def _exif_transpose(img: Image.Image) -> Image.Image:
    """Rotate/flip *img* to its upright orientation based on EXIF Orientation."""
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(img)
    except Exception:
        return img
