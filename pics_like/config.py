"""
config.py — application-wide constants and paths.

All tuneable knobs live here so that every other module can import
a single source of truth without hard-coding values.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Application data directory
# ---------------------------------------------------------------------------
# By default we store the database, thumbnails, and model cache inside a
# hidden directory next to the library being indexed.  This can be
# overridden via the PICS_LIKE_DATA_DIR environment variable.

APP_NAME = "pics-like"

DEFAULT_DATA_DIR = Path(os.environ.get("PICS_LIKE_DATA_DIR", "~/.pics-like")).expanduser()

DB_FILENAME = "index.db"
THUMBNAIL_DIR_NAME = "thumbnails"

# ---------------------------------------------------------------------------
# Supported image extensions
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".heic", ".heif"}
)

# ---------------------------------------------------------------------------
# Thumbnail settings
# ---------------------------------------------------------------------------

THUMBNAIL_SIZE: tuple[int, int] = (256, 256)   # max bounding box; aspect ratio preserved

# ---------------------------------------------------------------------------
# CLIP model
# ---------------------------------------------------------------------------

# open_clip model name and pretrained weights tag.
# "ViT-B/32" is fast and compact; swap for "ViT-L/14" for higher accuracy.
CLIP_MODEL_NAME: str = "ViT-B-32"
CLIP_PRETRAINED: str = "openai"

# Dimensionality of the CLIP embedding vector produced by the above model.
CLIP_EMBEDDING_DIM: int = 512

# ---------------------------------------------------------------------------
# Face recognition
# ---------------------------------------------------------------------------

# face_recognition uses HOG (fast) or CNN (accurate) detection.
# "hog"  → CPU-friendly, good for laptops
# "cnn"  → GPU-accelerated, much better recall on small/angled faces
FACE_DETECTION_MODEL: str = os.environ.get("FACE_DETECTION_MODEL", "hog")

# Euclidean distance threshold below which two face encodings are considered
# the same person.  Lower = stricter.  0.6 is the face_recognition default.
FACE_DISTANCE_THRESHOLD: float = 0.6

# ---------------------------------------------------------------------------
# HDBSCAN clustering
# ---------------------------------------------------------------------------

# Minimum cluster size: clusters smaller than this are labelled as noise (-1).
HDBSCAN_MIN_CLUSTER_SIZE: int = 3

# Minimum number of samples in a neighbourhood for a point to be a core point.
HDBSCAN_MIN_SAMPLES: int = 1

# Sub-clusters within this euclidean distance are merged into one identity group.
# face_recognition encodings for the same person typically sit 0.3–0.5 apart;
# different people are usually > 0.7 apart.  0.5 is a good merge threshold.
HDBSCAN_CLUSTER_SELECTION_EPSILON: float = 0.5

# Faces whose bounding-box height or width is smaller than this (pixels) are
# discarded before encoding — too small to be reliable.
MIN_FACE_SIZE: int = 40

# ---------------------------------------------------------------------------
# Search defaults
# ---------------------------------------------------------------------------

# Default cosine similarity threshold for text / visual search results.
DEFAULT_SIMILARITY_THRESHOLD: float = 0.20

# Maximum number of results returned by a search.
MAX_SEARCH_RESULTS: int = 200

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

GRADIO_SERVER_PORT: int = int(os.environ.get("PICS_LIKE_PORT", "7860"))
GRADIO_SERVER_NAME: str = os.environ.get("PICS_LIKE_HOST", "127.0.0.1")
