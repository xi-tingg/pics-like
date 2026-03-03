"""
app.py — Entry point for pics-like.

Usage
-----
    python app.py [--library /path/to/photos] [--port 7860] [--host 127.0.0.1]
    python app.py --index-only /path/to/photos     # headless indexing
"""

from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("pics-like")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = "pics-like — local photo search and organisation tool"
    )
    p.add_argument(
        "--library", metavar="DIR",
        help = "Photo library folder to open on startup",
    )
    p.add_argument(
        "--port", type=int, default=None,
        help = "Gradio server port (default: 7860 or PICS_LIKE_PORT env var)",
    )
    p.add_argument(
        "--host", default=None,
        help = "Gradio server host (default: 127.0.0.1 or PICS_LIKE_HOST env var)",
    )
    p.add_argument(
        "--index-only", metavar="DIR",
        help = "Run indexing headlessly on DIR and exit (no UI launched)",
    )
    p.add_argument(
        "--share", action="store_true",
        help = "Create a public Gradio share link",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # ── Headless indexing mode ───────────────────────────────────────────
    if args.index_only:
        from pathlib import Path
        from pics_like import config
        from pics_like.database import Database
        from pics_like.face_module import FaceClusterer
        from pics_like.indexer import Indexer

        lib = Path(args.index_only).expanduser().resolve()
        data_dir = config.DEFAULT_DATA_DIR / lib.name
        indexer = Indexer(lib, data_dir)

        logger.info("Indexing %s …", lib)
        for processed, total, current in indexer.run():
            pct = processed / max(total, 1) * 100
            print(f"\r[{pct:5.1f}%]  {processed}/{total}  {current}", end="", flush=True)
        print()

        db = Database(data_dir / config.DB_FILENAME)
        db.connect()
        clusterer = FaceClusterer(db)
        logger.info("Clustering faces …")
        clusterer.recluster()
        db.close()

        logger.info("Done.")
        sys.exit(0)

    # ── Gradio UI mode ───────────────────────────────────────────────────
    from pics_like import config
    from pics_like.ui import build_ui, _state

    # Pre-load library if provided
    if args.library:
        _state.set_library(args.library)
        logger.info("Pre-loaded library: %s", args.library)

    demo = build_ui()

    launch_kwargs: dict = {"share": args.share}
    if args.port:
        launch_kwargs["server_port"] = args.port
    if args.host:
        launch_kwargs["server_name"] = args.host

    demo.launch(
        server_name   = launch_kwargs.pop("server_name", config.GRADIO_SERVER_NAME),
        server_port   = launch_kwargs.pop("server_port", config.GRADIO_SERVER_PORT),
        allowed_paths = [str(config.DEFAULT_DATA_DIR)],
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()
