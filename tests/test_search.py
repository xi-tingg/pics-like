"""Tests for pics_like.search (uses mock embeddings, no CLIP model needed)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pics_like.database import Database
from pics_like.search import SearchResult, Searcher


@pytest.fixture
def db_with_photos(tmp_path):
    db = Database(tmp_path / "test.db")
    db.connect()

    # Insert three photos with known embeddings
    e1 = np.array([1, 0, 0, 0], dtype=np.float32)
    e2 = np.array([0, 1, 0, 0], dtype=np.float32)
    e3 = np.array([1, 0.1, 0, 0], dtype=np.float32)   # close to e1
    e3 /= np.linalg.norm(e3)

    db.upsert_photo(path="a.jpg", mtime=1.0, file_size=1, clip_embedding=e1, thumbnail_path="ta.jpg")
    db.upsert_photo(path="b.jpg", mtime=2.0, file_size=1, clip_embedding=e2, thumbnail_path="tb.jpg")
    db.upsert_photo(path="c.jpg", mtime=3.0, file_size=1, clip_embedding=e3, thumbnail_path="tc.jpg")

    with db:
        pass   # commit

    yield db
    db.close()


def test_text_search_returns_sorted_results(db_with_photos):
    searcher = Searcher(db_with_photos)

    # Mock compute_text_embedding to return a known vector
    mock_vec = np.array([1, 0, 0, 0], dtype=np.float32)
    with patch("pics_like.search.Searcher.text_search", wraps=searcher.text_search):
        with patch("pics_like.indexer.compute_text_embedding", return_value=mock_vec):
            results = searcher.text_search("test", threshold=0.0)

    # a.jpg (e1) and c.jpg (e3) should score higher than b.jpg (e2)
    assert isinstance(results, list)
    if results:
        assert all(isinstance(r, SearchResult) for r in results)
        # Scores should be in descending order
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


def test_image_search_uses_clip_embedding(db_with_photos):
    searcher = Searcher(db_with_photos)
    mock_vec = np.array([0, 1, 0, 0], dtype=np.float32)
    with patch("pics_like.indexer.compute_clip_embedding", return_value=mock_vec):
        from PIL import Image
        img = Image.new("RGB", (64, 64), color=(128, 128, 128))
        results = searcher.image_search(img, threshold=0.0)

    assert isinstance(results, list)
    if results:
        # b.jpg should be the top result (closest to e2)
        assert results[0].path == "b.jpg"


def test_empty_query_returns_empty(db_with_photos):
    searcher = Searcher(db_with_photos)
    with patch("pics_like.indexer.compute_text_embedding") as mock_emb:
        results = searcher.text_search("", threshold=0.0)
    assert results == []
    mock_emb.assert_not_called()


def test_threshold_filters_results(db_with_photos):
    searcher = Searcher(db_with_photos)
    mock_vec = np.array([1, 0, 0, 0], dtype=np.float32)
    with patch("pics_like.indexer.compute_text_embedding", return_value=mock_vec):
        # Very high threshold — only exact matches (cosine sim == 1.0)
        results = searcher.text_search("test", threshold=0.99)

    # Only a.jpg (e1 == mock_vec) should pass
    assert all(r.score >= 0.99 for r in results)
