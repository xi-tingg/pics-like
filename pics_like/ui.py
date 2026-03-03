"""
ui.py — Gradio web interface for pics-like.

Sections
--------
1. Indexing tab   : folder picker, index / re-index button, progress bar
2. Search tab     : text query, drag-and-drop image query, similarity slider,
                    results grid with thumbnails and checkboxes,
                    "Copy selected" action
3. People tab     : face cluster grid, label input, search-by-person

Run via:
    python app.py
or directly:
    python -m pics_like.ui
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Optional

import gradio as gr
from PIL import Image

from pics_like import config
from pics_like.database import Database
from pics_like.face_module import FaceClusterer
from pics_like.indexer import Indexer
from pics_like.search import SearchResult, Searcher

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state (one global instance per server process)
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self) -> None:
        self.library_dir: Optional[Path] = None
        self.data_dir:    Path = config.DEFAULT_DATA_DIR
        self.db:          Optional[Database] = None
        self.searcher:    Optional[Searcher] = None
        self._lock = threading.Lock()

    def set_library(self, library_dir: str) -> None:
        with self._lock:
            self.library_dir = Path(library_dir).expanduser().resolve()
            # Store index in a per-library subdirectory so multiple libraries
            # can coexist on the same machine.
            self.data_dir = (
                config.DEFAULT_DATA_DIR
                / self.library_dir.name
            )
            db_path = self.data_dir / config.DB_FILENAME
            if self.db:
                self.db.close()
            self.db = Database(db_path)
            self.db.connect()
            self.searcher = Searcher(self.db)

    def ready(self) -> bool:
        return self.db is not None and self.library_dir is not None


_state = AppState()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result_to_gallery_item(r: SearchResult) -> tuple[str, str]:
    """Return (image_path_or_thumb, caption) for a Gradio gallery."""
    display_path = r.thumbnail_path if r.thumbnail_path and Path(r.thumbnail_path).exists() else r.path
    caption = f"{Path(r.path).name}  [{r.score:.2f}]"
    if r.date_taken:
        caption += f"\n{r.date_taken[:10]}"
    return display_path, caption


def _load_image_safe(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Indexing logic (runs in a background thread, yields progress to Gradio)
# ---------------------------------------------------------------------------

def run_indexing(library_dir: str):
    """Generator that indexes photos and yields (progress_html, status_msg)."""
    if not library_dir or not os.path.isdir(library_dir):
        yield gr.update(value=0), "⚠ Please enter a valid folder path."
        return

    _state.set_library(library_dir)
    indexer = Indexer(_state.library_dir, _state.data_dir)

    last_total = 1
    for processed, total, current in indexer.run():
        last_total = total
        pct  = int(processed / max(total, 1) * 100)
        name = Path(current).name
        yield (
            gr.update(value=pct),
            f"Indexing {processed}/{total} — {name}",
        )

    # After indexing, re-cluster faces
    try:
        clusterer = FaceClusterer(_state.db)
        clusterer.recluster()
    except Exception as e:
        logger.warning("Face clustering failed: %s", e)

    if _state.searcher:
        _state.searcher.invalidate_cache()

    yield gr.update(value=100), f"✓ Indexed {last_total} photos."


# ---------------------------------------------------------------------------
# Search helpers
# ---------------------------------------------------------------------------

def do_text_search(query: str, threshold: float):
    if not _state.ready():
        return [], "Index a folder first."
    if not query.strip():
        return [], "Enter a search query."
    results = _state.searcher.text_search(query, threshold=threshold)
    gallery = [_result_to_gallery_item(r) for r in results]
    msg = f"{len(results)} result(s) for \"{query}\"."
    return gallery, msg


def do_image_search(image: Optional[Image.Image], threshold: float):
    if not _state.ready():
        return [], "Index a folder first."
    if image is None:
        return [], "Drop an image to search."
    results = _state.searcher.image_search(image, threshold=threshold)
    gallery = [_result_to_gallery_item(r) for r in results]
    msg = f"{len(results)} visually similar result(s)."
    return gallery, msg


def do_face_search(image: Optional[Image.Image], threshold: float):
    if not _state.ready():
        return [], "Index a folder first."
    if image is None:
        return [], "Drop an image containing the reference face."
    # Face threshold slider is a distance (0 = identical, 1 = completely different)
    # We invert the UI value so higher slider = more permissive
    dist_threshold = 1.0 - threshold
    results = _state.searcher.face_search(image, threshold=dist_threshold)
    gallery = [_result_to_gallery_item(r) for r in results]
    msg = f"{len(results)} photo(s) with matching faces."
    return gallery, msg


def do_person_search(name: str):
    if not _state.ready():
        return [], "Index a folder first."
    if not name.strip():
        return [], "Enter a person's name."
    results = _state.searcher.person_search(name)
    gallery = [_result_to_gallery_item(r) for r in results]
    msg = f"{len(results)} photo(s) tagged \"{name}\"."
    return gallery, msg


# ---------------------------------------------------------------------------
# Copy-selected action
# ---------------------------------------------------------------------------

def copy_selected(selected_indices: list[int], gallery_data: list, dest_folder: str):
    """Copy the selected gallery images to *dest_folder*."""
    if not selected_indices:
        return "No photos selected."
    if not dest_folder or not os.path.isdir(dest_folder):
        return "⚠ Please enter a valid destination folder."

    dest = Path(dest_folder)
    copied = 0
    for idx in selected_indices:
        try:
            src = Path(gallery_data[idx][0])   # gallery item is (path, caption)
            # Resolve thumbnail → original if needed
            if "thumbnail" in str(src) and _state.db:
                row = _state.db.conn.execute(
                    "SELECT path FROM photos WHERE thumbnail_path = ?", (str(src),)
                ).fetchone()
                if row:
                    src = Path(row["path"])
            shutil.copy2(src, dest / src.name)
            copied += 1
        except Exception as e:
            logger.warning("Failed to copy %s: %s", idx, e)

    return f"✓ Copied {copied} photo(s) to {dest_folder}."


# ---------------------------------------------------------------------------
# People / clusters tab helpers
# ---------------------------------------------------------------------------

def load_clusters():
    """Return cluster summary as a list of (thumbnail_path, caption) for the gallery."""
    if not _state.ready():
        return [], "Index a folder first."
    clusterer = FaceClusterer(_state.db)
    summary   = clusterer.cluster_summary()
    if not summary:
        return [], "No face clusters found. Index a folder with photos of people."

    gallery_items = []
    info_lines    = []
    for c in summary:
        label = c["label"] or f"Person #{c['cluster_id']}"
        cap   = f"{label}  ({c['photo_count']} photos)"
        if c["sample_thumbnails"]:
            gallery_items.append((c["sample_thumbnails"][0], cap))
        info_lines.append(f"**{cap}**  cluster_id={c['cluster_id']}")

    return gallery_items, "\n\n".join(info_lines)


def save_label(cluster_id_str: str, label: str):
    if not _state.ready():
        return "Index a folder first."
    try:
        cid = int(cluster_id_str)
    except ValueError:
        return "⚠ Enter a valid cluster ID (integer)."
    if not label.strip():
        return "⚠ Enter a name."
    clusterer = FaceClusterer(_state.db)
    clusterer.label_cluster(cid, label.strip())
    return f"✓ Cluster {cid} labelled \"{label.strip()}\"."


def recluster_faces():
    if not _state.ready():
        return "Index a folder first."
    clusterer = FaceClusterer(_state.db)
    assignments = clusterer.recluster()
    n = len({v for v in assignments.values() if v >= 0})
    return f"✓ Re-clustered: {n} identity group(s) found."


# ---------------------------------------------------------------------------
# Gradio UI definition
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="pics-like") as demo:
        gr.Markdown("# 📷 pics-like\nLocal photo search & organisation tool")

        # ── Shared state for gallery selection ─────────────────────────
        gallery_store = gr.State([])   # stores the current gallery items list

        # ================================================================
        # TAB 1: Indexing
        # ================================================================
        with gr.Tab("Index"):
            gr.Markdown("### Index your photo library")

            library_input = gr.Textbox(
                label       = "Photo library folder",
                placeholder = "/Users/you/Pictures",
                scale       = 4,
            )
            index_btn  = gr.Button("Index / Update", variant="primary")
            index_prog = gr.Slider(
                minimum = 0, maximum = 100, value = 0,
                label   = "Progress", interactive = False,
            )
            index_status = gr.Markdown("Ready.")

            index_btn.click(
                fn      = run_indexing,
                inputs  = [library_input],
                outputs = [index_prog, index_status],
            )

        # ================================================================
        # TAB 2: Search
        # ================================================================
        with gr.Tab("Search"):
            with gr.Row():
                with gr.Column(scale=3):
                    text_query = gr.Textbox(
                        label       = "Text search",
                        placeholder = "e.g. sunset over mountains, birthday cake, golden retriever",
                    )
                    text_search_btn = gr.Button("Search", variant="primary")

                with gr.Column(scale=2):
                    image_query = gr.Image(
                        label   = "Visual similarity (drag & drop)",
                        type    = "pil",
                        sources = ["upload", "clipboard"],
                    )
                    image_search_btn = gr.Button("Search by image")

            sim_slider = gr.Slider(
                minimum = 0.0, maximum = 1.0, value = config.DEFAULT_SIMILARITY_THRESHOLD,
                step    = 0.01,
                label   = "Similarity threshold  (higher = stricter)",
            )

            search_status  = gr.Markdown("")
            search_gallery = gr.Gallery(
                label        = "Results",
                columns      = 4,
                object_fit   = "cover",
                height       = "auto",
                allow_preview= True,
            )

            with gr.Row():
                dest_folder = gr.Textbox(
                    label       = "Destination folder for copy",
                    placeholder = "/Users/you/Desktop/selection",
                    scale       = 4,
                )
                copy_btn = gr.Button("Copy selected to folder", scale=1)
            copy_status = gr.Markdown("")

            # Wiring — text search
            def _text_search(query, threshold):
                gallery, msg = do_text_search(query, threshold)
                return gallery, msg, gallery   # last value updates gallery_store

            text_search_btn.click(
                fn      = _text_search,
                inputs  = [text_query, sim_slider],
                outputs = [search_gallery, search_status, gallery_store],
            )
            text_query.submit(
                fn      = _text_search,
                inputs  = [text_query, sim_slider],
                outputs = [search_gallery, search_status, gallery_store],
            )

            # Wiring — image search
            def _image_search(img, threshold):
                gallery, msg = do_image_search(img, threshold)
                return gallery, msg, gallery

            image_search_btn.click(
                fn      = _image_search,
                inputs  = [image_query, sim_slider],
                outputs = [search_gallery, search_status, gallery_store],
            )

            # Wiring — copy
            # Gradio Gallery doesn't expose checkboxes natively; we use
            # the select event to track a running list of selected indices.
            selected_indices = gr.State([])

            def toggle_selection(evt: gr.SelectData, current: list[int]):
                idx = evt.index
                if idx in current:
                    current.remove(idx)
                else:
                    current.append(idx)
                return current, f"{len(current)} selected."

            search_gallery.select(
                fn      = toggle_selection,
                inputs  = [selected_indices],
                outputs = [selected_indices, search_status],
            )

            copy_btn.click(
                fn      = copy_selected,
                inputs  = [selected_indices, gallery_store, dest_folder],
                outputs = [copy_status],
            )

        # ================================================================
        # TAB 3: Face / People search
        # ================================================================
        with gr.Tab("People"):
            gr.Markdown("### Face clusters")
            gr.Markdown(
                "Below are automatically detected identity groups. "
                "Click **Load clusters** to refresh, then label each person. "
                "Once labelled, search by name in the Search tab or use the "
                "person search below."
            )

            with gr.Row():
                load_clusters_btn   = gr.Button("Load clusters", variant="primary")
                recluster_btn       = gr.Button("Re-cluster faces")

            clusters_gallery = gr.Gallery(
                label      = "Face clusters (first sample per cluster)",
                columns    = 5,
                object_fit = "cover",
                height     = "auto",
            )
            clusters_info = gr.Markdown("")

            with gr.Row():
                cluster_id_input = gr.Textbox(
                    label       = "Cluster ID",
                    placeholder = "0",
                    scale       = 1,
                )
                cluster_label_input = gr.Textbox(
                    label       = "Name (e.g. Grandma)",
                    placeholder = "Grandma",
                    scale       = 3,
                )
                label_save_btn = gr.Button("Save label", scale=1)
            label_status = gr.Markdown("")

            gr.Markdown("---\n### Search by person name")
            with gr.Row():
                face_query_img = gr.Image(
                    label   = "Reference face photo (optional)",
                    type    = "pil",
                    sources = ["upload", "clipboard"],
                    scale   = 1,
                )
                person_name_input = gr.Textbox(
                    label       = "Or search by name",
                    placeholder = "Grandma",
                    scale       = 3,
                )
            face_sim_slider = gr.Slider(
                minimum = 0.0, maximum = 1.0, value = 0.5,
                step    = 0.01,
                label   = "Match strictness  (higher = stricter)",
            )
            with gr.Row():
                face_search_btn   = gr.Button("Search by face", variant="primary")
                person_search_btn = gr.Button("Search by name")

            face_status  = gr.Markdown("")
            face_gallery = gr.Gallery(
                label      = "Matching photos",
                columns    = 4,
                object_fit = "cover",
                height     = "auto",
            )

            # Wiring
            load_clusters_btn.click(
                fn      = load_clusters,
                inputs  = [],
                outputs = [clusters_gallery, clusters_info],
            )

            recluster_btn.click(
                fn      = recluster_faces,
                inputs  = [],
                outputs = [clusters_info],
            )

            label_save_btn.click(
                fn      = save_label,
                inputs  = [cluster_id_input, cluster_label_input],
                outputs = [label_status],
            )

            face_search_btn.click(
                fn      = lambda img, thr: do_face_search(img, thr),
                inputs  = [face_query_img, face_sim_slider],
                outputs = [face_gallery, face_status],
            )

            person_search_btn.click(
                fn      = lambda name: (
                    [_result_to_gallery_item(r) for r in _state.searcher.person_search(name)]
                    if _state.ready() else [],
                    f'Results for "{name}".' if _state.ready() else "Index first.",
                ),
                inputs  = [person_name_input],
                outputs = [face_gallery, face_status],
            )

    return demo


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------

def launch(**kwargs) -> None:
    """Build and launch the Gradio app."""
    demo = build_ui()
    demo.launch(
        server_name   = config.GRADIO_SERVER_NAME,
        server_port   = config.GRADIO_SERVER_PORT,
        theme         = gr.themes.Soft(),
        allowed_paths = [str(config.DEFAULT_DATA_DIR)],
        **kwargs,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    launch()
