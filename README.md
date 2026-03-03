# pics-like

A local photo search and organisation tool. Point it at a folder of photos and it lets you search them by natural language ("birthday cake", "sunset over water"), by dropping in a similar image, or by face — finding every photo that contains a specific person. Everything runs on your machine; no data leaves your device.

---

## Features

- **Text search** — describe what you're looking for in plain English; CLIP finds semantically matching photos even if the words never appear in the filename.
- **Visual similarity search** — drag and drop any image and find photos that look like it.
- **Face search** — drop in a photo of someone and find every other photo they appear in.
- **Face clustering** — automatically groups all detected faces into identity clusters so you can label them ("Grandma", "Alice") and search by name.
- **Incremental indexing** — only re-processes photos that have been added or modified since the last run.
- **EXIF metadata** — stores date taken, GPS coordinates, and camera model alongside each photo.
- **Copy to folder** — select results and copy the originals to a destination folder in one click.

---

## Installation

**Prerequisites:** Python 3.10+, `cmake`, and a C++ toolchain (needed to compile `dlib`).

On macOS:
```bash
brew install cmake
```

On Ubuntu/Debian:
```bash
sudo apt install cmake build-essential
```

Clone and install:
```bash
git clone https://github.com/yourname/pics-like.git
cd pics-like
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Launch the web UI

```bash
python app.py
```

Opens at **http://127.0.0.1:7860** by default.

### Command-line options

```
python app.py [--library /path/to/photos] [--port 7860] [--host 127.0.0.1] [--share]
```

| Flag | Description |
|------|-------------|
| `--library DIR` | Pre-load a photo folder on startup (skips the folder-picker step) |
| `--port PORT` | Change the server port (default: 7860, or set `PICS_LIKE_PORT`) |
| `--host HOST` | Change the bind address (default: 127.0.0.1, or set `PICS_LIKE_HOST`) |
| `--share` | Create a temporary public Gradio share link |

### Headless indexing (no UI)

Index a folder without opening the browser, then launch the UI separately:

```bash
python app.py --index-only /path/to/photos
python app.py --library    /path/to/photos
```

---

## How indexing works

When you click **Index / Update**, the tool walks the photo library recursively and processes each supported image file. For each photo it:

1. **Checks whether re-processing is needed** — compares the file's last-modified timestamp against what is stored in the database. Files that haven't changed since the last run are skipped entirely, making subsequent runs fast.

2. **Decodes the image and corrects orientation** — opens the file with Pillow and applies any EXIF rotation/flip so all further processing sees the correctly oriented image.

3. **Extracts EXIF metadata** — reads date taken, GPS latitude/longitude, and camera make/model from the image's embedded EXIF data. This is stored in SQLite and shown in search result captions.

4. **Generates a thumbnail** — writes a 256×256 JPEG thumbnail into `~/.pics-like/<library-name>/thumbnails/`, mirroring the source directory structure. Thumbnails are what the results grid displays; clicking one opens the full original.

5. **Computes a CLIP embedding** — passes the full-resolution image through OpenAI's ViT-B/32 vision encoder (via `open_clip`). The output is a 512-dimensional float32 vector that encodes the visual and semantic content of the image. This vector is stored as a binary blob in SQLite. At search time, your text query (or query image) is encoded the same way and the results are the library images with the highest cosine similarity.

6. **Detects and encodes faces** — finds all faces in the image using `face_recognition` (dlib under the hood), filters out any face bounding boxes smaller than 40×40 pixels (too small to be reliable), and computes a 128-dimensional face encoding for each remaining face. Encodings are stored in a separate `face_encodings` table linked back to the photo.

7. **Prunes deleted files** — after the scan completes, any database rows whose source file no longer exists are removed, along with their face encodings (cascaded automatically by the foreign-key constraint).

After indexing, face clustering runs automatically (see below).

### Supported formats

`.jpg` `.jpeg` `.png` `.gif` `.bmp` `.tiff` `.tif` `.webp` `.heic` `.heif`

HEIC/HEIF requires the optional `pillow-heif` package (`pip install pillow-heif`).

---

## How face clustering works

Face clustering turns the raw per-face encodings into labellable identity groups.

1. **All face encodings are loaded** from the database into a matrix of shape `(N_faces, 128)`.

2. **HDBSCAN** (Hierarchical Density-Based Spatial Clustering of Applications with Noise) is run over this matrix using euclidean distance. Key parameters:
   - `min_cluster_size = 3` — a person needs to appear in at least 3 photos to form a cluster; lone detections are labelled noise (`-1`).
   - `cluster_selection_epsilon = 0.5` — sub-clusters within euclidean distance 0.5 of each other are merged into one identity. This is the most important parameter: face_recognition encodings for the same person across different photos typically sit 0.3–0.5 apart, while different people are usually > 0.7 apart.
   - `cluster_selection_method = "eom"` (Excess of Mass) — produces larger, more stable clusters than the leaf method.

3. **Assignments are persisted** in the `face_clusters` table (`face_id → cluster_id`). Cluster id `-1` means the face was too isolated to be grouped.

4. **Labels** you assign in the People tab are stored in the `cluster_labels` table and survive re-clustering (you need to re-apply labels after a full re-cluster if cluster IDs shift).

### Tuning clustering accuracy

All parameters live in `pics_like/config.py`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `HDBSCAN_CLUSTER_SELECTION_EPSILON` | `0.5` | Higher → merges more aggressively (fewer, bigger clusters). Lower → stricter (more clusters, less cross-person mixing). |
| `HDBSCAN_MIN_CLUSTER_SIZE` | `3` | Raise if you have a large library and want to ignore people who appear rarely. |
| `MIN_FACE_SIZE` | `40` | Increase to filter out more background/crowd faces. |
| `FACE_DETECTION_MODEL` | `"hog"` | Switch to `"cnn"` for better detection of small or angled faces (slower, GPU-accelerated). |

---

## How search works

### Text search

Your query is tokenised and passed through CLIP's text encoder, producing a 512-d vector in the same embedding space as the image vectors. Cosine similarity is computed against every indexed photo and results are returned sorted by score. Because CLIP is trained on image–caption pairs, the similarity is semantic: searching "dog at the beach" will surface photos of dogs near water even if no such caption was ever attached to the file.

### Visual similarity search

Drop in any image and it is run through the same CLIP image encoder used during indexing. The resulting embedding is compared against the index using cosine similarity, ranking photos by how visually and semantically similar they are to the query image.

### Face search

Drop in a photo containing the reference person. The tool detects the first face in the image, computes its 128-d encoding, then finds all indexed faces within a configurable euclidean distance threshold (`FACE_DISTANCE_THRESHOLD = 0.6` by default). Results are deduplicated per photo and sorted by distance.

### Person search (by name)

After you label a face cluster in the People tab, you can type that name in the person search box. The tool looks up the cluster id for that label and returns every photo that contains at least one face assigned to that cluster.

---

## Database schema

The SQLite database is stored at `~/.pics-like/<library-name>/index.db`.

```
photos
  id, path, mtime, file_size,
  date_taken, latitude, longitude, camera_make, camera_model,
  clip_embedding (BLOB – 512 × float32),
  thumbnail_path

face_encodings
  id, photo_id (FK → photos), encoding (BLOB – 128 × float64),
  top, right_, bottom, left_   ← bounding box in the original image

face_clusters
  face_id (FK → face_encodings), cluster_id   ← -1 = noise

cluster_labels
  cluster_id, label
```

---

## Project structure

```
pics-like/
├── app.py                  # CLI entry point
├── requirements.txt
├── pyproject.toml
├── pics_like/
│   ├── config.py           # All tunable constants
│   ├── database.py         # SQLite schema and CRUD helpers
│   ├── indexer.py          # Scanning, CLIP, EXIF, thumbnails, face detection
│   ├── face_module.py      # HDBSCAN clustering, label management, face search
│   ├── search.py           # Searcher: text, image, face, and person search
│   └── ui.py               # Gradio web interface
└── tests/
    ├── test_database.py
    ├── test_indexer.py
    └── test_search.py
```

---

## Libraries used

| Library | Purpose |
|---------|---------|
| [open_clip](https://github.com/mlfoundations/open_clip) | Loads OpenAI's CLIP model (ViT-B/32) to encode images and text queries into a shared 512-d embedding space for semantic search. |
| [PyTorch](https://pytorch.org) | Tensor operations and model inference backend for CLIP. Uses MPS on Apple Silicon, CUDA on NVIDIA GPUs, and CPU otherwise. |
| [face_recognition](https://github.com/ageitgey/face_recognition) | Detects face bounding boxes and computes 128-d face encodings using dlib's ResNet model. |
| [dlib](http://dlib.net) | Underlying C++ library used by face_recognition for HOG/CNN face detection and the ResNet face encoder. |
| [hdbscan](https://hdbscan.readthedocs.io) | Clusters face encodings into identity groups without requiring a pre-specified number of clusters, handling noise gracefully. |
| [Pillow](https://pillow.readthedocs.io) | Opens and decodes images, applies EXIF-based rotation, generates thumbnails, and handles all image format conversions. |
| [scikit-learn](https://scikit-learn.org) | Computes cosine similarity between the query embedding and the full library matrix for text and visual search ranking. |
| [NumPy](https://numpy.org) | Array operations: stacking embedding matrices, serialising/deserialising blobs, computing face distances. |
| [Gradio](https://gradio.app) | Builds the local web interface — tabs, gallery, sliders, file upload, and event wiring — with no front-end code required. |
| [SQLite](https://www.sqlite.org) (stdlib) | Stores the persistent index: photo metadata, CLIP embeddings, face encodings, cluster assignments, and user labels. |

---

## Running the tests

```bash
source .venv/bin/activate
pip install pytest
pytest tests/ -v
```

Tests use mocked CLIP embeddings so no model download is needed to run them.
