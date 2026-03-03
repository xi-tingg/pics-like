"""Tests for pics_like.database."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pics_like.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    d.connect()
    yield d
    d.close()


def test_upsert_and_retrieve_photo(db):
    embedding = np.random.randn(512).astype(np.float32)
    photo_id = db.upsert_photo(
        path="test.jpg",
        mtime=1234567890.0,
        file_size=100_000,
        clip_embedding=embedding,
        thumbnail_path="thumb.jpg",
    )
    assert photo_id > 0

    row = db.get_photo_by_path("test.jpg")
    assert row is not None
    assert row["path"] == "test.jpg"


def test_upsert_is_idempotent(db):
    kwargs = dict(path="test.jpg", mtime=1.0, file_size=1)
    id1 = db.upsert_photo(**kwargs)
    id2 = db.upsert_photo(**kwargs)
    assert id1 == id2
    assert len(db.all_photos()) == 1


def test_face_insert_and_retrieve(db):
    pid = db.upsert_photo(path="p.jpg", mtime=1.0, file_size=1)
    enc = np.random.randn(128).astype(np.float64)
    fid = db.insert_face(photo_id=pid, encoding=enc, bbox=(10, 20, 30, 5))
    assert fid > 0

    faces = db.faces_for_photo(pid)
    assert len(faces) == 1
    assert faces[0]["top"] == 10


def test_cluster_labels(db):
    db.set_cluster_label(0, "Alice")
    db.set_cluster_label(1, "Bob")
    labels = db.all_cluster_labels()
    assert labels[0] == "Alice"
    assert labels[1] == "Bob"

    # Overwrite
    db.set_cluster_label(0, "Alicia")
    assert db.get_cluster_label(0) == "Alicia"


def test_delete_photo_cascades_faces(db):
    pid = db.upsert_photo(path="p.jpg", mtime=1.0, file_size=1)
    enc = np.random.randn(128).astype(np.float64)
    db.insert_face(photo_id=pid, encoding=enc, bbox=(0, 0, 0, 0))
    db.delete_photo("p.jpg")
    assert db.faces_for_photo(pid) == []


def test_photos_with_embeddings(db):
    emb = np.ones(512, dtype=np.float32)
    db.upsert_photo(path="a.jpg", mtime=1.0, file_size=1, clip_embedding=emb)
    db.upsert_photo(path="b.jpg", mtime=2.0, file_size=1)   # no embedding
    result = db.photos_with_embeddings()
    assert len(result) == 1
    assert result[0][1] == "a.jpg"
