"""I/O helpers.

OpenCV on Windows uses ANSI code pages for file paths, so paths that
contain non-ASCII characters (e.g. the Chinese working directory used by
this course project) can make ``cv2.imread`` / ``cv2.VideoCapture`` fail
silently.  ``ascii_io_path`` hides a file behind an ASCII-only temporary
hard link / copy so OpenCV only ever sees an ASCII path.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Tuple


def is_ascii_path(path: os.PathLike | str) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def resolve_project_path(path: os.PathLike | str) -> Path:
    """Return an absolute path, resolving relative paths against the project root."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent.parent / p
    return p


@contextmanager
def ascii_io_path(path: os.PathLike | str) -> Iterator[Tuple[Path, bool]]:
    """Yield a path that is safe to pass to OpenCV functions.

    Yields ``(ascii_path, is_temporary)``.  When ``path`` already is ASCII
    the original path is returned unchanged and ``is_temporary`` is False.
    Otherwise a hard link (or copy as fallback) is created in the system
    temp directory and removed on exit.
    """
    p = Path(path)
    if is_ascii_path(str(p.resolve())):
        yield p, False
        return

    tmp_dir = Path(tempfile.gettempdir()) / "vc_ascii_io"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ascii_name = f"{uuid.uuid4().hex[:12]}_{p.suffix}"
    tmp_path = tmp_dir / ascii_name
    linked = False
    try:
        try:
            os.link(p.resolve(), tmp_path)
            linked = True
        except OSError:
            shutil.copy2(p, tmp_path)
        yield tmp_path, True
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def copy_to_ascii_tmp(path: os.PathLike | str) -> Path:
    """Copy a file to an ASCII temp path (caller is responsible for removal)."""
    p = Path(path)
    if is_ascii_path(str(p.resolve())):
        return p
    tmp_dir = Path(tempfile.gettempdir()) / "vc_ascii_io"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / f"{uuid.uuid4().hex[:12]}_{p.name.encode('ascii', 'ignore').decode() or p.suffix}"
    if not out.suffix:
        out = out.with_suffix(p.suffix)
    shutil.copy2(p, out)
    return out


def safe_output_path(path: os.PathLike | str) -> Path:
    """Return an ASCII path to write an output file to.

    If the requested destination contains non-ASCII characters we write to
    an ASCII temp file with the same suffix; call ``move_into_place``
    afterwards to relocate it.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if is_ascii_path(str(p.resolve())):
        return p
    tmp_dir = Path(tempfile.gettempdir()) / "vc_ascii_io"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / f"{uuid.uuid4().hex[:12]}{p.suffix}"


def move_into_place(written: Path, destination: os.PathLike | str) -> Path:
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(written).resolve() == dest.resolve():
        return dest
    try:
        os.replace(written, dest)
    except OSError:
        shutil.move(str(written), str(dest))
    return dest


def get_video_info(video_path: os.PathLike | str) -> dict:
    import cv2

    with ascii_io_path(resolve_project_path(video_path)) as (p, _):
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()
    info["duration_s"] = round(info["frame_count"] / info["fps"], 2) if info["fps"] else 0.0
    return info
