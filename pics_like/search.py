"""
search.py — Text query, visual similarity, and face search over the index.

All three search modes return a list of SearchResult objects sorted by
descending similarity score.

Public API
----------
    from pics_like.search import Searcher

    searcher = Searcher(db)

    # Text search
    results = searcher.text_search("golden retriever playing in snow", threshold=0.25)

    # Visual similarity (provide a PIL Image or file path)
    results = searcher.image_search("/path/to/query.jpg", threshold=0.20)

    # Face search
    results = searcher.face_search("/path/to/person.jpg", threshold=0.5)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

from pics_like.config import DEFAULT_SIMILARITY_THRESHOLD, MAX_SEARCH_RESULTS
from pics_like.database import Database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    photo_id:       int
    path:           str
    thumbnail_path: Optional[str]
    score:          float          # cosine similarity [0, 1] or face distance [0, 1]
    date_taken:     Optional[str]
    latitude:       Optional[float]
    longitude:      Optional[float]


# ---------------------------------------------------------------------------
# Searcher
# ---------------------------------------------------------------------------

class Searcher:
    """Perform semantic and face-based searches against the indexed library.

    Parameters
    ----------
    db:
        An open (connected) Database instance.
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        # Lazily loaded — populated on first search call that needs them
        self._cached_embeddings: Optional[tuple[list[int], list[str], np.ndarray]] = None

    # ------------------------------------------------------------------
    # Internal: embedding cache
    # ------------------------------------------------------------------

    def _load_embeddings(self, force: bool = False) -> tuple[list[int], list[str], np.ndarray]:
        """Return (photo_ids, paths, embedding_matrix) from the database.

        The result is cached in memory.  Pass *force=True* to reload after
        new photos are indexed.
        """
        if self._cached_embeddings is None or force:
            rows = self.db.photos_with_embeddings()
            if not rows:
                self._cached_embeddings = ([], [], np.empty((0,), dtype=np.float32))
            else:
                ids   = [r[0] for r in rows]
                paths = [r[1] for r in rows]
                mat   = np.stack([r[2] for r in rows])   # (N, D)
                self._cached_embeddings = (ids, paths, mat)
        return self._cached_embeddings

    def invalidate_cache(self) -> None:
        """Call after re-indexing to force embedding reload on next search."""
        self._cached_embeddings = None

    # ------------------------------------------------------------------
    # Internal: ranking
    # ------------------------------------------------------------------

    def _rank(
        self,
        query_vector: np.ndarray,
        threshold: float,
        top_k: int,
    ) -> list[SearchResult]:
        """Compute cosine similarities and return ranked SearchResult list."""
        ids, paths, mat = self._load_embeddings()
        if mat.shape[0] == 0:
            return []

        # query_vector: shape (D,)  →  (1, D) for sklearn
        sims = cosine_similarity(query_vector.reshape(1, -1), mat)[0]   # (N,)

        # Filter and sort
        order = np.argsort(sims)[::-1]
        results: list[SearchResult] = []

        for idx in order:
            score = float(sims[idx])
            if score < threshold:
                break
            photo_id = ids[idx]
            path     = paths[idx]

            # Fetch metadata from DB (only columns we need)
            row = self.db.conn.execute(
                "SELECT thumbnail_path, date_taken, latitude, longitude FROM photos WHERE id = ?",
                (photo_id,),
            ).fetchone()

            results.append(
                SearchResult(
                    photo_id       = photo_id,
                    path           = path,
                    thumbnail_path = row["thumbnail_path"] if row else None,
                    score          = score,
                    date_taken     = row["date_taken"]     if row else None,
                    latitude       = row["latitude"]       if row else None,
                    longitude      = row["longitude"]      if row else None,
                )
            )
            if len(results) >= top_k:
                break

        return results

    # ------------------------------------------------------------------
    # Text search
    # ------------------------------------------------------------------

    def text_search(
        self,
        query: str,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        top_k: int = MAX_SEARCH_RESULTS,
    ) -> list[SearchResult]:
        """Search the library using a natural-language text query.

        Parameters
        ----------
        query:
            Free-text description, e.g. "birthday cake with candles".
        threshold:
            Minimum cosine similarity score [0, 1] for a result to be included.
        top_k:
            Maximum number of results to return.
        """
        from pics_like.indexer import compute_text_embedding  # avoid circular at module level

        if not query.strip():
            return []

        logger.debug("Text search: %r", query)
        query_vec = compute_text_embedding(query)
        return self._rank(query_vec, threshold=threshold, top_k=top_k)

    # ------------------------------------------------------------------
    # Visual similarity search
    # ------------------------------------------------------------------

    def image_search(
        self,
        query_image: Union[str, Path, Image.Image],
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        top_k: int = MAX_SEARCH_RESULTS,
    ) -> list[SearchResult]:
        """Find photos visually similar to *query_image*.

        Parameters
        ----------
        query_image:
            Either a file path (str / Path) or an already-opened PIL Image.
        threshold:
            Minimum cosine similarity.
        top_k:
            Maximum results.
        """
        from pics_like.indexer import compute_clip_embedding  # avoid circular at module level

        if isinstance(query_image, (str, Path)):
            img = Image.open(query_image).convert("RGB")
        else:
            img = query_image.convert("RGB")

        logger.debug("Image search from %s", query_image if isinstance(query_image, (str, Path)) else "<PIL Image>")
        query_vec = compute_clip_embedding(img)
        return self._rank(query_vec, threshold=threshold, top_k=top_k)

    # ------------------------------------------------------------------
    # Face search
    # ------------------------------------------------------------------

    def face_search(
        self,
        query_image: Union[str, Path, Image.Image],
        threshold: float = 0.5,
        top_k: int = MAX_SEARCH_RESULTS,
    ) -> list[SearchResult]:
        """Find photos containing faces similar to those in *query_image*.

        Parameters
        ----------
        query_image:
            Image that contains the reference face.
        threshold:
            Maximum face Euclidean distance (lower = stricter match).
        top_k:
            Maximum results.

        Notes
        -----
        If *query_image* contains multiple faces, the first detected face is
        used as the query.  Returns an empty list if no face is detected in
        the query image.
        """
        from pics_like.face_module import encode_faces_from_image, FaceClusterer

        # Resolve to a file path for face_recognition.load_image_file
        if isinstance(query_image, Image.Image):
            import tempfile, os
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            query_image.save(tmp.name, format="JPEG")
            path_for_encoding = tmp.name
            cleanup = True
        else:
            path_for_encoding = str(query_image)
            cleanup = False

        try:
            encodings = encode_faces_from_image(path_for_encoding)
        finally:
            if cleanup:
                try:
                    os.unlink(path_for_encoding)
                except OSError:
                    pass

        if not encodings:
            logger.info("No face detected in query image.")
            return []

        query_encoding = encodings[0]
        clusterer      = FaceClusterer(self.db)
        face_hits      = clusterer.find_similar_faces(
            query_encoding, top_k=top_k, threshold=threshold
        )

        results: list[SearchResult] = []
        for hit in face_hits:
            row = self.db.conn.execute(
                "SELECT date_taken, latitude, longitude FROM photos WHERE id = ?",
                (hit["photo_id"],),
            ).fetchone()
            # Convert face distance to a similarity-like score: 1 - normalised_dist
            score = max(0.0, 1.0 - hit["distance"] / threshold)
            results.append(
                SearchResult(
                    photo_id       = hit["photo_id"],
                    path           = hit["path"],
                    thumbnail_path = hit["thumbnail_path"],
                    score          = score,
                    date_taken     = row["date_taken"]  if row else None,
                    latitude       = row["latitude"]    if row else None,
                    longitude      = row["longitude"]   if row else None,
                )
            )

        return results

    # ------------------------------------------------------------------
    # Cluster-based person search (by name label)
    # ------------------------------------------------------------------

    def person_search(
        self,
        name: str,
        top_k: int = MAX_SEARCH_RESULTS,
    ) -> list[SearchResult]:
        """Return photos tagged with face cluster *name*.

        Parameters
        ----------
        name:
            The user-assigned label for a face cluster (case-insensitive).
        """
        from pics_like.face_module import FaceClusterer

        clusterer = FaceClusterer(self.db)
        photo_rows = clusterer.photos_for_label(name)

        results: list[SearchResult] = []
        for row in photo_rows[:top_k]:
            results.append(
                SearchResult(
                    photo_id       = row["id"],
                    path           = row["path"],
                    thumbnail_path = row["thumbnail_path"],
                    score          = 1.0,
                    date_taken     = row["date_taken"],
                    latitude       = row["latitude"],
                    longitude      = row["longitude"],
                )
            )
        return results
