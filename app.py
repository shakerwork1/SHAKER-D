#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Live Thumbnail Studio  --  Python edition
=========================================
A small local web app (Flask) that serves the thumbnail editor (index.html) and
does the heavy image work on the server:

  * /api/auto-mask  : detects text (EasyOCR, Arabic + English)  -> returns a mask
  * /api/inpaint    : removes whatever the mask covers           -> LaMa (best)
                                                                   or OpenCV (fallback)

Run:
    python app.py                  # then open http://localhost:5000
    python app.py --batch          # clean ALL images in this folder -> ./cleaned/

Put this file, index.html and your 18 images (IMG1.jpeg, MIG2.jpeg, ...) in ONE folder.
From your phone (same Wi-Fi) open the "Phone" address printed in the console.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import re
import socket
import sys
import threading
from pathlib import Path

try:  # Windows consoles are often not UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "cleaned"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

# --------------------------------------------------------------------------
# Optional engines (loaded lazily, failures never crash the server)
# --------------------------------------------------------------------------
_lock = threading.RLock()
_state = {"lama": None, "lama_err": None, "ocr": None, "ocr_err": None}


def installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except Exception:
        return False


def cuda_available() -> bool:
    try:
        import torch  # type: ignore
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_lama():
    with _lock:
        if _state["lama"] is not None:
            return _state["lama"]
        if _state["lama_err"] or not installed("simple_lama_inpainting"):
            return None
        try:
            print("[LaMa] loading model (first run downloads ~200 MB) ...")
            from simple_lama_inpainting import SimpleLama  # type: ignore
            _state["lama"] = SimpleLama()
            print("[LaMa] ready")
        except Exception as e:  # noqa: BLE001
            _state["lama_err"] = str(e)
            print("[LaMa] unavailable:", e)
        return _state["lama"]


def get_ocr():
    with _lock:
        if _state["ocr"] is not None:
            return _state["ocr"]
        if _state["ocr_err"] or not installed("easyocr"):
            return None
        try:
            print("[OCR] loading EasyOCR (ar+en) ... first run downloads models")
            import easyocr  # type: ignore
            _state["ocr"] = easyocr.Reader(["ar", "en"], gpu=cuda_available(), verbose=False)
            print("[OCR] ready")
        except Exception as e:  # noqa: BLE001
            _state["ocr_err"] = str(e)
            print("[OCR] unavailable:", e)
        return _state["ocr"]


# --------------------------------------------------------------------------
# Image processing
# --------------------------------------------------------------------------
def detect_text_mask(rgb: np.ndarray, pad: int = 10, min_area: float = 120.0):
    """Return (mask uint8 0/255, number_of_boxes) for text found in an RGB image."""
    reader = get_ocr()
    if reader is None:
        raise RuntimeError("EasyOCR is not installed. Run: pip install easyocr")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    with _lock:
        results = reader.readtext(
            bgr, text_threshold=0.5, low_text=0.3, link_threshold=0.4,
            canvas_size=2560, mag_ratio=1.0,
        )
    mask = np.zeros(rgb.shape[:2], np.uint8)
    n = 0
    for box, _text, _conf in results:
        pts = np.array(box, dtype=np.int32)
        if cv2.contourArea(pts) < min_area:
            continue
        cv2.fillPoly(mask, [pts], 255)
        n += 1
    if pad > 0 and n:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        mask = cv2.dilate(mask, k)
    return mask, n


def _expand(a0: int, a1: int, limit: int, minsz: int):
    need = minsz - (a1 - a0)
    if need > 0:
        a0 = max(0, a0 - need // 2)
        a1 = min(limit, a1 + (need - need // 2))
        extra = minsz - (a1 - a0)
        if extra > 0:
            a0 = max(0, a0 - extra)
            a1 = min(limit, a1 + extra)
    return a0, a1


def _feather_composite(orig: np.ndarray, out: np.ndarray, mask: np.ndarray) -> np.ndarray:
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 2.0)
    soft = np.clip(soft * 1.5, 0, 1)[..., None]
    mixed = out.astype(np.float32) * soft + orig.astype(np.float32) * (1.0 - soft)
    return np.clip(mixed, 0, 255).astype(np.uint8)


def inpaint(rgb: np.ndarray, mask: np.ndarray, grow: int = 3):
    """Fill the masked area. Works on a cropped window around the mask for speed.
    Returns (result_rgb, engine_name)."""
    h, w = mask.shape
    if grow > 0:  # swallow anti-aliased text edges
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k)
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return rgb, "none"

    margin, minsz = 96, 384
    x0, x1 = _expand(max(0, int(xs.min()) - margin), min(w, int(xs.max()) + 1 + margin), w, minsz)
    y0, y1 = _expand(max(0, int(ys.min()) - margin), min(h, int(ys.max()) + 1 + margin), h, minsz)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    mcrop = np.ascontiguousarray(mask[y0:y1, x0:x1])

    out, engine = None, "opencv"
    lama = get_lama()
    if lama is not None:
        try:
            res = lama(Image.fromarray(crop), Image.fromarray(mcrop))
            o = np.array(res.convert("RGB"))
            if o.shape[:2] != crop.shape[:2]:
                o = cv2.resize(o, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
            out, engine = o, "lama"
        except Exception as e:  # noqa: BLE001
            print("[LaMa] failed, falling back to OpenCV:", e)
    if out is None:
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        res = cv2.inpaint(bgr, mcrop, 6, cv2.INPAINT_TELEA)
        out, engine = cv2.cvtColor(res, cv2.COLOR_BGR2RGB), "opencv"

    result = rgb.copy()
    result[y0:y1, x0:x1] = _feather_composite(crop, out, mcrop)
    return result, engine


def read_rgb(file_storage) -> np.ndarray:
    return np.array(Image.open(file_storage).convert("RGB"))


def read_mask(file_storage, size_wh) -> np.ndarray:
    m = Image.open(file_storage)
    if m.mode in ("RGBA", "LA"):
        a = np.array(m.split()[-1])
    else:
        a = np.array(m.convert("L"))
    w, h = size_wh
    if a.shape[1] != w or a.shape[0] != h:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    return ((a > 30).astype(np.uint8)) * 255


def png_buffer(arr: np.ndarray, mode: str) -> io.BytesIO:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG")
    buf.seek(0)
    return buf


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
def list_images():
    names = [p.name for p in BASE_DIR.iterdir()
             if p.is_file() and p.suffix.lower() in IMG_EXT and not p.name.lower().startswith("thumbnail-")]

    def key(s: str):
        m = re.search(r"\d+", s)
        return (int(m.group()) if m else 10 ** 9, s.lower())

    return sorted(names, key=key)


def safe_image(name: str) -> Path:
    if "/" in name or "\\" in name or Path(name).suffix.lower() not in IMG_EXT:
        abort(404)
    p = BASE_DIR / name
    if not p.is_file():
        abort(404)
    return p


@app.get("/")
def index():
    p = BASE_DIR / "index.html"
    if not p.is_file():
        return "index.html is missing next to app.py", 500
    resp = send_file(p, mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/status")
def api_status():
    return jsonify(
        lama_installed=installed("simple_lama_inpainting"),
        ocr_installed=installed("easyocr"),
        lama_ready=_state["lama"] is not None,
        ocr_ready=_state["ocr"] is not None,
        lama_error=_state["lama_err"],
        ocr_error=_state["ocr_err"],
    )


@app.get("/api/images")
def api_images():
    return jsonify(images=list_images())


@app.get("/img/<path:name>")
def img(name):
    safe_image(name)
    return send_from_directory(BASE_DIR, name)


_thumb_cache: dict = {}


@app.get("/thumb/<path:name>")
def thumb(name):
    p = safe_image(name)
    key = (p.name, p.stat().st_mtime_ns)
    data = _thumb_cache.get(key)
    if data is None:
        im = Image.open(p).convert("RGB")
        im.thumbnail((360, 360))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        data = buf.getvalue()
        _thumb_cache[key] = data
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "max-age=300"})


@app.post("/api/auto-mask")
def api_auto_mask():
    try:
        f = request.files.get("image")
        if f is None:
            return jsonify(error="image is missing"), 400
        pad = max(0, min(60, int(request.form.get("pad", 10))))
        rgb = read_rgb(f)
        mask, n = detect_text_mask(rgb, pad=pad)
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 255, 70, 120, mask
        resp = send_file(png_buffer(rgba, "RGBA"), mimetype="image/png")
        resp.headers["X-Boxes"] = str(n)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except RuntimeError as e:
        return jsonify(error=str(e)), 501
    except Exception as e:  # noqa: BLE001
        return jsonify(error=str(e)), 500


@app.post("/api/inpaint")
def api_inpaint():
    try:
        fi, fm = request.files.get("image"), request.files.get("mask")
        if fi is None or fm is None:
            return jsonify(error="image and mask are required"), 400
        rgb = read_rgb(fi)
        mask = read_mask(fm, (rgb.shape[1], rgb.shape[0]))
        out, engine = inpaint(rgb, mask)
        resp = send_file(png_buffer(out, "RGB"), mimetype="image/png")
        resp.headers["X-Engine"] = engine
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except Exception as e:  # noqa: BLE001
        return jsonify(error=str(e)), 500


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def run_batch(pad: int):
    OUT_DIR.mkdir(exist_ok=True)
    names = list_images()
    print(f"Cleaning {len(names)} images -> {OUT_DIR}")
    for name in names:
        rgb = np.array(Image.open(BASE_DIR / name).convert("RGB"))
        mask, n = detect_text_mask(rgb, pad=pad)
        out, engine = inpaint(rgb, mask) if n else (rgb, "none")
        Image.fromarray(out).save(OUT_DIR / (Path(name).stem + ".png"))
        print(f"  {name}: {n} text boxes, engine={engine}")
    print("Done.")


def preload():
    get_lama()
    get_ocr()


def main():
    ap = argparse.ArgumentParser(description="Live Thumbnail Studio (Python)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    ap.add_argument("--batch", action="store_true", help="auto-clean every image in this folder into ./cleaned")
    ap.add_argument("--pad", type=int, default=10, help="extra margin (px) around detected text")
    ap.add_argument("--no-preload", action="store_true", help="do not load AI models at start-up")
    a = ap.parse_args()

    if a.batch:
        run_batch(a.pad)
        return

    print("=" * 60)
    print(f"  PC    : http://localhost:{a.port}")
    print(f"  Phone : http://{lan_ip()}:{a.port}   (same Wi-Fi)")
    print(f"  LaMa installed: {installed('simple_lama_inpainting')}   EasyOCR installed: {installed('easyocr')}")
    print("=" * 60)
    if not a.no_preload:
        threading.Thread(target=preload, daemon=True).start()
    app.run(host=a.host, port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
