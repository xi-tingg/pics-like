"""
face_module.py — Face detection, encoding, HDBSCAN clustering, and
                 cluster-label management.

Public API
----------
    from pics_like.face_module import FaceClusterer

    clusterer = FaceClusterer(db)
    clusterer.recluster()          # rebuilds face_clusters table
    print(clusterer.cluster_summary())
    clusterer.label_cluster(0, "Grandma")

    # Find all photos containing a given person
    photos = clusterer.photos_for_label("Grandma")

    # Find photos that contain a face similar to a query image
    from pics_like.face_module import encode_faces_from_image
    encodings = encode_faces_from_image("/path/to/query.jpg")
    results   = clusterer.find_similar_faces(encodings[0], top_k=20)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from pics_like.config import (
    FACE_DETECTION_MODEL,
    FACE_DISTANCE_THRESHOLD,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    HDBSCAN_CLUSTER_SELECTION_EPSILON,
)
from pics_like.database import Database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _import_face_recognition():
    try:
        import face_recognition  # type: ignore
        return face_recognition
    except ImportError as exc:
        raise ImportError(
            "face_recognition is required for face features. "
            "Install it with:  pip install face_recognition"
        ) from exc


def _import_hdbscan():
    try:
        import hdbscan  # type: ignore
        return hdbscan
    except ImportError as exc:
        raise ImportError(
            "hdbscan is required for face clustering. "
            "Install it with:  pip install hdbscan"
        ) from exc


# ---------------------------------------------------------------------------
# Standalone helpers (usable without a Database)
# ---------------------------------------------------------------------------

def encode_faces_from_image(image_path: str | Path) -> list[np.ndarray]:
    """Detect faces in *image_path* and return their 128-d encodings.

    Returns an empty list if no faces are detected or if the file cannot be
    opened.  Raises ImportError if face_recognition is not installed.
    """
    fr = _import_face_recognition()
    try:
        img_array = fr.load_image_file(str(image_path))
    except Exception as exc:
        logger.warning("Could not load image %s: %s", image_path, exc)
        return []

    locations = fr.face_locations(img_array, model=FACE_DETECTION_MODEL)
    if not locations:
        return []
    return fr.face_encodings(img_array, locations)


# ---------------------------------------------------------------------------
# FaceClusterer
# ---------------------------------------------------------------------------

class FaceClusterer:
    """Manages HDBSCAN clustering of face encodings stored in the database.

    Parameters
    ----------
    db:
        An open (connected) Database instance.
    """

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def recluster(self) -> dict[int, int]:
        """Run HDBSCAN over all stored face encodings and persist the result.

        Returns
        -------
        assignments:
            {face_id: cluster_id} — cluster_id == -1 means noise.
        """
        hdbscan_mod = _import_hdbscan()

        face_data = self.db.all_face_encodings()   # [(face_id, np.ndarray), ...]

        if not face_data:
            logger.info("No faces in index; skipping clustering.")
            return {}

        face_ids   = [fid for fid, _ in face_data]
        embeddings = np.stack([enc for _, enc in face_data])

        if len(face_ids) < HDBSCAN_MIN_CLUSTER_SIZE:
            # Too few faces to form any cluster — label everything noise
            assignments = {fid: -1 for fid in face_ids}
        else:
            clusterer = hdbscan_mod.HDBSCAN(
                min_cluster_size            = HDBSCAN_MIN_CLUSTER_SIZE,
                min_samples                 = HDBSCAN_MIN_SAMPLES,
                metric                      = "euclidean",
                cluster_selection_epsilon   = HDBSCAN_CLUSTER_SELECTION_EPSILON,
                cluster_selection_method    = "eom",
            )
            labels = clusterer.fit_predict(embeddings)
            assignments = {fid: int(lbl) for fid, lbl in zip(face_ids, labels)}

        with self.db:
            self.db.replace_all_clusters(assignments)

        n_clusters = len({v for v in assignments.values() if v >= 0})
        n_noise    = sum(1 for v in assignments.values() if v == -1)
        logger.info("Clustering complete: %d clusters, %d noise faces.", n_clusters, n_noise)
        return assignments

    # ------------------------------------------------------------------
    # Cluster introspection
    # ------------------------------------------------------------------

    def cluster_summary(self) -> list[dict]:
        """Return a list of dicts describing each cluster.

        Each dict has keys:
            cluster_id  : int
            label       : str or None
            face_count  : int
            photo_count : int
            sample_thumbnails : list[str]  (up to 5 thumbnail paths)
        """
        cluster_ids = self.db.all_cluster_ids()
        labels      = self.db.all_cluster_labels()
        summary     = []

        for cid in cluster_ids:
            photos = self.db.photos_in_cluster(cid)
            thumbs = [
                p["thumbnail_path"]
                for p in photos[:5]
                if p["thumbnail_path"]
            ]
            summary.append(
                {
                    "cluster_id":        cid,
                    "label":             labels.get(cid),
                    "photo_count":       len(photos),
                    "sample_thumbnails": thumbs,
                }
            )

        return summary

    # ------------------------------------------------------------------
    # Label management
    # ------------------------------------------------------------------

    def label_cluster(self, cluster_id: int, name: str) -> None:
        """Assign a human-readable *name* to *cluster_id*."""
        with self.db:
            self.db.set_cluster_label(cluster_id, name)

    def photos_for_label(self, name: str) -> list:
        """Return all photo rows that contain faces from the cluster named *name*."""
        labels = self.db.all_cluster_labels()
        for cid, lbl in labels.items():
            if lbl.lower() == name.lower():
                return self.db.photos_in_cluster(cid)
        return []

    def photos_for_cluster(self, cluster_id: int) -> list:
        return self.db.photos_in_cluster(cluster_id)

    # ------------------------------------------------------------------
    # Face similarity search
    # ------------------------------------------------------------------

    def find_similar_faces(
        self,
        query_encoding: np.ndarray,
        top_k: int = 50,
        threshold: float = FACE_DISTANCE_THRESHOLD,
    ) -> list[dict]:
        """Find photos whose faces are close to *query_encoding*.

        Parameters
        ----------
        query_encoding:
            128-d face encoding (e.g. from encode_faces_from_image()).
        top_k:
            Maximum number of results to return.
        threshold:
            Maximum Euclidean distance for a match.

        Returns
        -------
        List of dicts with keys: photo_id, path, thumbnail_path, distance.
        Sorted by distance ascending (closest first).
        """
        fr = _import_face_recognition()

        all_faces = self.db.all_face_encodings()   # [(face_id, encoding), ...]
        if not all_faces:
            return []

        face_ids   = [fid for fid, _ in all_faces]
        encodings  = np.stack([enc for _, enc in all_faces])

        distances  = fr.face_distance(encodings, query_encoding)

        hits: list[dict] = []
        seen_photos: set[int] = set()

        # Sort by distance
        order = np.argsort(distances)
        for idx in order:
            dist = float(distances[idx])
            if dist > threshold:
                break
            fid  = face_ids[idx]
            # Look up which photo this face belongs to
            row = self.db.conn.execute(
                """
                SELECT p.id, p.path, p.thumbnail_path
                FROM face_encodings fe
                JOIN photos p ON p.id = fe.photo_id
                WHERE fe.id = ?
                """,
                (fid,),
            ).fetchone()
            if row and row["id"] not in seen_photos:
                seen_photos.add(row["id"])
                hits.append(
                    {
                        "photo_id":       row["id"],
                        "path":           row["path"],
                        "thumbnail_path": row["thumbnail_path"],
                        "distance":       dist,
                    }
                )
            if len(hits) >= top_k:
                break

        return hits
