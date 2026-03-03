"""Tests for pics_like.indexer (EXIF parsing, thumbnail, incremental logic)."""

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from pics_like.database import Database
from pics_like.indexer import (
    Indexer,
    extract_exif,
    make_thumbnail,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_library(tmp_path):
    """Create a small fake photo library with 3 JPEG files."""
    lib = tmp_path / "photos"
    lib.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        img = Image.new("RGB", (64, 64), color=(100, 150, 200))
        img.save(lib / name, format="JPEG")
    return lib


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_extract_exif_no_exif():
    img = Image.new("RGB", (10, 10))
    result = extract_exif(img)
    assert result["date_taken"]   is None
    assert result["latitude"]     is None
    assert result["longitude"]    is None
    assert result["camera_make"]  is None
    assert result["camera_model"] is None


def test_make_thumbnail(tmp_path):
    img  = Image.new("RGB", (1024, 768), color=(255, 0, 0))
    out  = tmp_path / "thumb.jpg"
    make_thumbnail(img, out)
    assert out.exists()
    thumb = Image.open(out)
    assert thumb.width  <= 256
    assert thumb.height <= 256


def test_indexer_scans_all_photos(tiny_library, data_dir):
    """Indexer should find all 3 images."""
    indexer = Indexer(tiny_library, data_dir)

    dummy_emb = np.zeros(512, dtype=np.float32)
    with patch("pics_like.indexer.compute_clip_embedding", return_value=dummy_emb), \
         patch("pics_like.indexer._detect_faces", return_value=[]):
        progress = list(indexer.run())

    totals = [t for _, t, _ in progress]
    assert totals[-1] == 3
    processed = [p for p, _, _ in progress]
    assert processed[-1] == 3


def test_indexer_is_incremental(tiny_library, data_dir):
    """Second run should not re-index unchanged files."""
    indexer = Indexer(tiny_library, data_dir)
    dummy_emb = np.zeros(512, dtype=np.float32)

    compute_calls = []

    def fake_clip(img):
        compute_calls.append(1)
        return dummy_emb

    with patch("pics_like.indexer.compute_clip_embedding", side_effect=fake_clip), \
         patch("pics_like.indexer._detect_faces", return_value=[]):
        list(indexer.run())   # first run

    first_run_calls = len(compute_calls)

    with patch("pics_like.indexer.compute_clip_embedding", side_effect=fake_clip), \
         patch("pics_like.indexer._detect_faces", return_value=[]):
        list(indexer.run())   # second run — files unchanged

    # Second run should not call compute_clip_embedding for any file
    assert len(compute_calls) == first_run_calls


def test_indexer_reindexes_modified_file(tiny_library, data_dir):
    """Modifying a file's mtime should trigger re-indexing."""
    indexer = Indexer(tiny_library, data_dir)
    dummy_emb = np.zeros(512, dtype=np.float32)

    compute_calls = []

    def fake_clip(img):
        compute_calls.append(1)
        return dummy_emb

    with patch("pics_like.indexer.compute_clip_embedding", side_effect=fake_clip), \
         patch("pics_like.indexer._detect_faces", return_value=[]):
        list(indexer.run())

    calls_after_first = len(compute_calls)

    # Touch one file to advance its mtime
    target = tiny_library / "a.jpg"
    t = time.time() + 10
    os.utime(target, (t, t))

    with patch("pics_like.indexer.compute_clip_embedding", side_effect=fake_clip), \
         patch("pics_like.indexer._detect_faces", return_value=[]):
        list(indexer.run())

    assert len(compute_calls) == calls_after_first + 1
