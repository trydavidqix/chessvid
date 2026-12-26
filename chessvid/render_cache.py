"""Lossless, content-addressed segment visual cache (no timeline overlays).

Only segment-local frames are stored. The final encoder adds the teacher's
mouth animation and global progress bar in order, so editing the length of one
segment cannot make all the other segments' visuals stale.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

import chess
import PIL
from PIL import Image, features

from . import render


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_data(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def renderer_digest() -> str:
    """Include actual font bytes, implementation and rendering library versions.

    Paths (which may reveal user details) stay out of on-disk manifests.
    """
    home = Path(__file__).parent
    fonts = [render.font(path, 16).path for path in (render.CJK, render.CJK_B, render.DEJA)]
    return digest_data({
        "sources": {name: file_digest(home / name) for name in (
            "board.py", "render.py", "clip.py", "segment.py", "eval.py", "render_cache.py")},
        "fonts": [file_digest(path) for path in fonts],
        "theme": asdict(render.DEFAULT_THEME),
        "pillow": PIL.__version__, "freetype": features.version_module("freetype2"),
        "raqm": features.version_feature("raqm"), "chess": chess.__version__,
    })


def cache_path(directory: str, key: str) -> Path:
    return Path(directory) / (key + ".zip")


def is_valid(path: Path, key: str, frame_count: int, size: tuple[int, int]) -> bool:
    """Check a complete cache artifact without trusting file contents or names."""
    try:
        if path.with_suffix(".sha256").read_text(encoding="ascii") != file_digest(path):
            return False
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("manifest.json"))
            repeats = meta["repeats"]
            if (meta["key"] != key or meta["size"] != list(size) or not repeats or
                    any(type(n) is not int or n <= 0 for n in repeats) or
                    sum(repeats) != frame_count):
                return False
            return all(archive.getinfo(f"{i}.rgb").file_size == size[0] * size[1] * 3
                       for i in range(len(repeats)))
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile):
        return False


def write_cache(path: Path, key: str, frames, frame_count: int,
                size: tuple[int, int]) -> Path:
    """Publish only fully written segments; failures leave no valid cache hit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        data = Path(tmp) / "frames.zip"
        repeats = []
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for i, (frame, repeat) in enumerate(frames):
                if frame.mode != "RGB" or frame.size != size or repeat <= 0:
                    raise RuntimeError("Invalid segment frame")
                archive.writestr(f"{i}.rgb", frame.tobytes())
                repeats.append(repeat)
            if sum(repeats) != frame_count:
                raise RuntimeError("Segment cache frame count mismatch")
            archive.writestr("manifest.json", json.dumps({
                "key": key, "size": list(size), "repeats": repeats}))
        checksum = Path(tmp) / "checksum"
        checksum.write_text(file_digest(data), encoding="ascii")
        os.replace(data, path)
        os.replace(checksum, path.with_suffix(".sha256"))
    return path


def read_cache(path: Path, size: tuple[int, int]):
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("manifest.json"))
        for i, repeat in enumerate(meta["repeats"]):
            yield Image.frombytes("RGB", size, archive.read(f"{i}.rgb")), repeat
