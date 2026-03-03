"""
database.py — SQLite schema, connection management, and low-level helpers.

Schema overview
---------------
photos
    One row per indexed image.  Stores path, mtime, EXIF metadata, CLIP
    embedding (as a binary blob of float32), and thumbnail path.

face_encodings
    One row per detected face.  Stores the 128-d face_recognition encoding
    as a binary blob and a foreign-key back to the parent photo.

face_clusters
    Maps each face_encoding row to a cluster id produced by HDBSCAN.
    Cluster id -1 means noise (unclassifiable).

cluster_labels
    User-assigned names for each cluster id (e.g. "Grandma").

Usage
-----
    from pics_like.database import Database

    db = Database("/path/to/index.db")
    with db:           # context manager commits / rolls back automatically
        db.upsert_photo(...)
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import struct
from pathlib import Path
from typing import Generator, Iterable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Schema SQL
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS photos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT    NOT NULL UNIQUE,
    mtime           REAL    NOT NULL,           -- os.path.getmtime value
    file_size       INTEGER,
    -- EXIF
    date_taken      TEXT,                       -- ISO-8601 string or NULL
    latitude        REAL,
    longitude       REAL,
    camera_make     TEXT,
    camera_model    TEXT,
    -- CLIP
    clip_embedding  BLOB,                       -- float32 array, raw bytes
    -- Thumbnail
    thumbnail_path  TEXT
);

CREATE TABLE IF NOT EXISTS face_encodings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id    INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    encoding    BLOB    NOT NULL,               -- 128 × float64, raw bytes
    -- bounding box of the face in the original image (top, right, bottom, left)
    top         INTEGER,
    right_      INTEGER,
    bottom      INTEGER,
    left_       INTEGER
);

CREATE TABLE IF NOT EXISTS face_clusters (
    face_id     INTEGER PRIMARY KEY REFERENCES face_encodings(id) ON DELETE CASCADE,
    cluster_id  INTEGER NOT NULL               -- -1 = noise
);

CREATE TABLE IF NOT EXISTS cluster_labels (
    cluster_id  INTEGER PRIMARY KEY,
    label       TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photos_path     ON photos(path);
CREATE INDEX IF NOT EXISTS idx_faces_photo_id  ON face_encodings(photo_id);
CREATE INDEX IF NOT EXISTS idx_clusters_cid    ON face_clusters(cluster_id);
"""


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _encode_array(arr: np.ndarray) -> bytes:
    """Serialise a numpy array to raw bytes (preserving dtype)."""
    return arr.astype(arr.dtype).tobytes()


def _decode_float32(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _decode_float64(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float64)


# ---------------------------------------------------------------------------
# Database class
# ---------------------------------------------------------------------------

class Database:
    """Thin wrapper around a SQLite connection for the pics-like index."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    # ------------------------------------------------------------------
    # Context-manager / connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._apply_schema()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "Database":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._conn:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        # Leave connection open — caller can reuse the instance.

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected. Call connect() or use as a context manager.")
        return self._conn

    def _apply_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Photos table
    # ------------------------------------------------------------------

    def get_photo_by_path(self, path: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM photos WHERE path = ?", (path,)
        ).fetchone()

    def upsert_photo(
        self,
        *,
        path: str,
        mtime: float,
        file_size: int,
        date_taken: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        camera_make: Optional[str] = None,
        camera_model: Optional[str] = None,
        clip_embedding: Optional[np.ndarray] = None,
        thumbnail_path: Optional[str] = None,
    ) -> int:
        """Insert or replace a photo row; returns the row id."""
        blob = _encode_array(clip_embedding.astype(np.float32)) if clip_embedding is not None else None
        cursor = self.conn.execute(
            """
            INSERT INTO photos
                (path, mtime, file_size, date_taken, latitude, longitude,
                 camera_make, camera_model, clip_embedding, thumbnail_path)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET
                mtime           = excluded.mtime,
                file_size       = excluded.file_size,
                date_taken      = excluded.date_taken,
                latitude        = excluded.latitude,
                longitude       = excluded.longitude,
                camera_make     = excluded.camera_make,
                camera_model    = excluded.camera_model,
                clip_embedding  = excluded.clip_embedding,
                thumbnail_path  = excluded.thumbnail_path
            """,
            (
                path, mtime, file_size, date_taken, latitude, longitude,
                camera_make, camera_model, blob, thumbnail_path,
            ),
        )
        # Retrieve actual id (works for both INSERT and UPDATE paths)
        row = self.conn.execute("SELECT id FROM photos WHERE path = ?", (path,)).fetchone()
        return row["id"]

    def delete_photo(self, path: str) -> None:
        """Remove a photo and cascade-delete its face encodings / clusters."""
        self.conn.execute("DELETE FROM photos WHERE path = ?", (path,))

    def all_photos(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM photos").fetchall()

    def photos_with_embeddings(self) -> list[tuple[int, str, np.ndarray]]:
        """Return (id, path, embedding) for every indexed photo that has a CLIP vector."""
        rows = self.conn.execute(
            "SELECT id, path, clip_embedding FROM photos WHERE clip_embedding IS NOT NULL"
        ).fetchall()
        return [(r["id"], r["path"], _decode_float32(r["clip_embedding"])) for r in rows]

    # ------------------------------------------------------------------
    # Face encodings table
    # ------------------------------------------------------------------

    def insert_face(
        self,
        *,
        photo_id: int,
        encoding: np.ndarray,
        bbox: tuple[int, int, int, int],   # top, right, bottom, left
    ) -> int:
        blob = _encode_array(encoding.astype(np.float64))
        cursor = self.conn.execute(
            """
            INSERT INTO face_encodings (photo_id, encoding, top, right_, bottom, left_)
            VALUES (?,?,?,?,?,?)
            """,
            (photo_id, blob, bbox[0], bbox[1], bbox[2], bbox[3]),
        )
        return cursor.lastrowid

    def faces_for_photo(self, photo_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM face_encodings WHERE photo_id = ?", (photo_id,)
        ).fetchall()

    def delete_faces_for_photo(self, photo_id: int) -> None:
        self.conn.execute("DELETE FROM face_encodings WHERE photo_id = ?", (photo_id,))

    def all_face_encodings(self) -> list[tuple[int, np.ndarray]]:
        """Return (face_id, encoding) for every face in the index."""
        rows = self.conn.execute("SELECT id, encoding FROM face_encodings").fetchall()
        return [(r["id"], _decode_float64(r["encoding"])) for r in rows]

    # ------------------------------------------------------------------
    # Face clusters table
    # ------------------------------------------------------------------

    def replace_all_clusters(self, assignments: dict[int, int]) -> None:
        """Overwrite the face_clusters table with new HDBSCAN assignments.

        Parameters
        ----------
        assignments:
            Mapping of face_id → cluster_id.
        """
        self.conn.execute("DELETE FROM face_clusters")
        self.conn.executemany(
            "INSERT INTO face_clusters (face_id, cluster_id) VALUES (?,?)",
            list(assignments.items()),
        )

    def cluster_assignments(self) -> dict[int, int]:
        """Return {face_id: cluster_id} for all clustered faces."""
        rows = self.conn.execute("SELECT face_id, cluster_id FROM face_clusters").fetchall()
        return {r["face_id"]: r["cluster_id"] for r in rows}

    def photos_in_cluster(self, cluster_id: int) -> list[sqlite3.Row]:
        """Return photo rows for all photos that contain a face in *cluster_id*."""
        return self.conn.execute(
            """
            SELECT DISTINCT p.*
            FROM photos p
            JOIN face_encodings fe ON fe.photo_id = p.id
            JOIN face_clusters   fc ON fc.face_id  = fe.id
            WHERE fc.cluster_id = ?
            """,
            (cluster_id,),
        ).fetchall()

    def all_cluster_ids(self) -> list[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT cluster_id FROM face_clusters WHERE cluster_id >= 0"
        ).fetchall()
        return [r["cluster_id"] for r in rows]

    # ------------------------------------------------------------------
    # Cluster labels table
    # ------------------------------------------------------------------

    def set_cluster_label(self, cluster_id: int, label: str) -> None:
        self.conn.execute(
            """
            INSERT INTO cluster_labels (cluster_id, label) VALUES (?,?)
            ON CONFLICT(cluster_id) DO UPDATE SET label = excluded.label
            """,
            (cluster_id, label),
        )

    def get_cluster_label(self, cluster_id: int) -> Optional[str]:
        row = self.conn.execute(
            "SELECT label FROM cluster_labels WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        return row["label"] if row else None

    def all_cluster_labels(self) -> dict[int, str]:
        """Return {cluster_id: label} for every labelled cluster."""
        rows = self.conn.execute("SELECT cluster_id, label FROM cluster_labels").fetchall()
        return {r["cluster_id"]: r["label"] for r in rows}
