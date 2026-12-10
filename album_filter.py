#!/usr/bin/env python3
"""
Album Cover Hand Filter
=======================

Frame a rectangle between your two hands, pinch thumb + index on BOTH hands
to "click", and an album-cover-style live filter gets stamped there.

    python album_filter.py                      # run with webcam 0
    python album_filter.py --styles covers.json # add custom covers
    python album_filter.py --pick-slot covers/my_cover.png

Layout of this file
-------------------
  utils ............ colours, rect maths, text helpers, model download
  text ............. TrueType rendering via Pillow (any script, e.g. Devanagari) + compositing
  Style ............ data-driven cover style + parsing/loading (covers.json + built-ins)
  effects .......... pixelate / grain / bw / duotone / blur / posterize / tint / contrast /
                     saturation / vignette / sketch
  decor ............ barcode / label / sparkles / text / advisory / scribbles / stamp
  face stickers .... procedural stickers pinned to face-mesh landmarks
  Sticker .......... one placed cover: cached static layers + live per-frame content
  HandTracker ...... MediaPipe Tasks HandLandmarker (VIDEO mode)
  Segmenter ........ MediaPipe Tasks ImageSegmenter (confidence masks)
  FaceTracker ...... MediaPipe Tasks FaceLandmarker (only if a style uses face stickers)
  Gesture .......... two-hand pinch state machine (pure logic, testable)
  App .............. glue: per-frame pipeline, drawing, keys
  main ............. camera loop, CLI, --pick-slot helper
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

try:   # Pillow renders TrueType fonts (Hindi, Times, Helvetica...); optional
    from PIL import Image as PILImage, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    PILImage = ImageDraw = ImageFont = None

APP_NAME = "Album Cover Hand Filter"
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SHOTS_DIR = ROOT / "screenshots"

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                               "selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/1/face_landmarker.task",
}

MAX_STICKERS = 24          # oldest covers are dropped beyond this, to keep FPS sane
MIN_BOX_PX = 60            # ignore boxes smaller than this on either side

Rect = tuple[int, int, int, int]          # x, y, w, h (pixels)
BGR = tuple[int, int, int]


# =============================================================================
# utils
# =============================================================================
def log(msg: str) -> None:
    print(f"[album] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[album] WARNING: {msg}", file=sys.stderr, flush=True)


def hex_to_bgr(value) -> BGR:
    """'#RRGGBB' / 'RRGGBB' / '#RGB' -> (b, g, r)."""
    s = str(value).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"bad colour {value!r} (expected '#RRGGBB')")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def clamp_rect(x: float, y: float, w: float, h: float, W: int, H: int) -> Optional[Rect]:
    """Intersect a rect with the frame [0,W)x[0,H). None if nothing is left."""
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(W, int(round(x + w))), min(H, int(round(y + h)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def fit_aspect(rect: Rect, aspect: Optional[float]) -> Rect:
    """Largest rect of the given aspect (w/h) centred inside `rect`."""
    x, y, w, h = rect
    if not aspect or aspect <= 0 or w <= 0 or h <= 0:
        return rect
    if w / h > aspect:
        nw, nh = h * aspect, float(h)
    else:
        nw, nh = float(w), w / aspect
    nx, ny = x + (w - nw) / 2, y + (h - nh) / 2
    return (int(round(nx)), int(round(ny)), max(1, int(round(nw))), max(1, int(round(nh))))


def slot_to_px(slot: Sequence[float], w: int, h: int) -> Rect:
    """Normalised [x, y, w, h] inside a cover -> pixel rect, clamped inside the cover."""
    sx, sy, sw, sh = slot
    x0 = min(max(int(round(sx * w)), 0), w - 1)
    y0 = min(max(int(round(sy * h)), 0), h - 1)
    x1 = min(max(int(round((sx + sw) * w)), x0 + 1), w)
    y1 = min(max(int(round((sy + sh) * h)), y0 + 1), h)
    return (x0, y0, x1 - x0, y1 - y0)


def fit_frame(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    """Centre-crop to the target aspect, then resize (no stretching)."""
    fh, fw = frame.shape[:2]
    if (fw, fh) == (w, h):
        return frame
    target = w / h
    if fw / fh > target:
        cw = int(round(fh * target))
        x0 = (fw - cw) // 2
        frame = frame[:, x0:x0 + cw]
    elif fw / fh < target:
        ch = int(round(fw / target))
        y0 = (fh - ch) // 2
        frame = frame[y0:y0 + ch]
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def premult_over(dst: np.ndarray, src_bgra: np.ndarray) -> np.ndarray:
    """Composite a straight-alpha BGRA image over a premultiplied BGRA canvas."""
    a = src_bgra[..., 3:4].astype(np.float32) / 255.0
    src_p = np.concatenate([src_bgra[..., :3].astype(np.float32) * a, a * 255.0], axis=2)
    out = src_p + dst.astype(np.float32) * (1.0 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def alpha_over_bgr(dst_bgr: np.ndarray, src_bgra: np.ndarray) -> np.ndarray:
    """Composite a straight-alpha BGRA image over an opaque BGR image."""
    a = src_bgra[..., 3:4].astype(np.float32) / 255.0
    out = src_bgra[..., :3].astype(np.float32) * a + dst_bgr.astype(np.float32) * (1.0 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


FONTS = {
    "simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "duplex": cv2.FONT_HERSHEY_DUPLEX,
    "triplex": cv2.FONT_HERSHEY_TRIPLEX,
    "complex": cv2.FONT_HERSHEY_COMPLEX,
    "script": cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    "plain": cv2.FONT_HERSHEY_PLAIN,
}


def draw_text_fit(img: np.ndarray, text: str, center: tuple[float, float], height_px: float,
                  max_width: float, color, font: int = cv2.FONT_HERSHEY_DUPLEX,
                  weight: float = 1.6) -> None:
    """Draw text centred at `center`, cap-height ~height_px, shrunk to fit max_width."""
    if not text or height_px < 2:
        return
    (_, th1), _ = cv2.getTextSize(text, font, 1.0, 1)
    scale = height_px / max(th1, 1)
    thick = max(1, int(round(scale * weight)))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    if tw > max_width > 0:
        scale *= max_width / tw
        thick = max(1, int(round(scale * weight)))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    org = (int(round(center[0] - tw / 2)), int(round(center[1] + th / 2)))
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def put_label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.6,
              color: BGR = (255, 255, 255), bg: BGR = (0, 0, 0), alpha: float = 0.55,
              thickness: int = 1, pad: int = 5) -> None:
    """Text with a semi-transparent box behind it. org = top-left of the box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    H, W = img.shape[:2]
    x0, y0 = max(0, org[0]), max(0, org[1])
    x1, y1 = min(W, x0 + tw + 2 * pad), min(H, y0 + th + base + 2 * pad)
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi.astype(np.float32) * (1 - alpha) + np.array(bg, np.float32) * alpha).astype(np.uint8)
    cv2.putText(img, text, (x0 + pad, y0 + pad + th), font, scale, color, thickness, cv2.LINE_AA)


def ensure_model(name: str) -> Path:
    """Return ./models/<name>, downloading it first if missing."""
    path = MODELS_DIR / name
    if path.exists() and path.stat().st_size > 0:
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    url = MODEL_URLS[name]
    tmp = path.with_name(path.name + ".part")
    log(f"downloading {name} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001 - surface any network/SSL error nicely
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download {name}: {e}\n"
            f"  Download it manually and save it as {path}\n  URL: {url}") from e
    log(f"saved {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
    return path


# =============================================================================
# TrueType text (Pillow) + premultiplied compositing
# =============================================================================
FONT_DIRS = [
    Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"),
    Path("/Library/Fonts"), Path.home() / "Library" / "Fonts",
    Path("/usr/share/fonts/truetype"), Path("C:/Windows/Fonts"),
]
ADVISORY_FONTS = [("HelveticaNeue.ttc", "Condensed Bold"), ("Arial Narrow Bold.ttf", None),
                  ("Impact.ttf", None)]
_warned: set = set()


def warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        warn(msg)


def resolve_font(spec, base_dir: Optional[Path] = None) -> Optional[Path]:
    """Font file name/path (or a list of fallbacks) -> existing file.
    Relative names are looked up next to covers.json, in the project, then in the system font folders."""
    names = [spec] if isinstance(spec, (str, Path)) else list(spec or [])
    for name in names:
        p = Path(str(name)).expanduser()
        cands = [p] if p.is_absolute() else ([base_dir / p] if base_dir else []) + [ROOT / p] + [d / p for d in FONT_DIRS]
        for c in cands:
            if c.is_file():
                return c
    return None


@lru_cache(maxsize=64)
def _face_index(path: str, style: str) -> int:
    """Index of the face called `style` inside a .ttc collection (0 if not found / not given)."""
    if not style or PILImage is None:
        return 0
    want = style.lower()
    for i in range(64):
        try:
            f = ImageFont.truetype(path, 12, index=i)
        except OSError:
            break
        if f.getname()[1].lower() == want:
            return i
    warn_once(f"font {Path(path).name}: no face named {style!r}, using the default face")
    return 0


@lru_cache(maxsize=1)
def advisory_font() -> Optional[tuple]:
    for name, style in ADVISORY_FONTS:
        p = resolve_font(name)
        if p is not None:
            return (p, style)
    return None


def _text_mask(text: str, font_path: Path, font_style: Optional[str], size: int,
               tracking: float) -> Optional[np.ndarray]:
    """Anti-aliased coverage mask (uint8) of one line of text, cropped tight to the ink."""
    font = ImageFont.truetype(str(font_path), size, index=_face_index(str(font_path), font_style or ""))
    track = tracking * size
    if track:
        widths = [font.getlength(ch) for ch in text]
        total = sum(widths) + track * (len(text) - 1)
    else:
        total = font.getlength(text)
    pad = size
    img = PILImage.new("L", (int(total + 2 * pad), int(size * 2.4 + 2 * pad)), 0)
    draw = ImageDraw.Draw(img)
    if track:
        x = float(pad)
        for ch, wd in zip(text, widths):
            draw.text((x, pad), ch, font=font, fill=255)
            x += wd + track
    else:
        draw.text((pad, pad), text, font=font, fill=255)
    a = np.asarray(img)
    ys, xs = np.nonzero(a)
    if not len(xs):
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render_text(text: str, font_path: Path, font_style: Optional[str], color: BGR, *,
                ink_h: Optional[float] = None, ink_w: Optional[float] = None,
                max_w: Optional[float] = None, tracking: float = 0.0,
                shadow: Optional[BGR] = None, shadow_offset=(0.0, 0.0)) -> Optional[np.ndarray]:
    """Render text with a TrueType font -> tight PREMULTIPLIED BGRA image.

    Size: the ink is `ink_h` px tall, or exactly `ink_w` px wide if given; then shrunk to `max_w`.
    shadow_offset is (dx, dy) as a fraction of the ink height."""
    if PILImage is None or not text:
        return None
    probe = _text_mask(text, font_path, font_style, 100, tracking)
    if probe is None:
        return None
    ph, pw = probe.shape
    scale = (ink_w / pw) if ink_w else ((ink_h or ph) / ph)
    if max_w and pw * scale > max_w:
        scale = max_w / pw
    mask = _text_mask(text, font_path, font_style, max(4, int(round(100 * scale))), tracking)
    if mask is None:
        return None
    h, w = mask.shape
    dx, dy = (int(round(shadow_offset[0] * h)), int(round(shadow_offset[1] * h))) if shadow else (0, 0)
    out = np.zeros((h + abs(dy), w + abs(dx), 4), np.uint8)
    tx, ty = max(0, -dx), max(0, -dy)

    def layer(colour, x0, y0):
        lay = np.zeros_like(out)
        a = mask.astype(np.float32)[..., None] / 255.0
        lay[y0:y0 + h, x0:x0 + w, :3] = (np.array(colour, np.float32) * a + 0.5).astype(np.uint8)
        lay[y0:y0 + h, x0:x0 + w, 3] = mask
        return lay

    if shadow is not None:
        out = layer(shadow, tx + dx, ty + dy)
    paste_premult(out, layer(color, tx, ty), out.shape[1] / 2, out.shape[0] / 2)
    return out


def paste_premult(dst: np.ndarray, src: np.ndarray, cx: float, cy: float) -> None:
    """Composite a premultiplied BGRA `src` centred at (cx, cy) onto `dst` in place.
    dst may be premultiplied BGRA or opaque BGR. Clipped to dst."""
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    dx0, dy0, dx1, dy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = src[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0].astype(np.float32)
    d = dst[dy0:dy1, dx0:dx1].astype(np.float32)
    inv = 1.0 - s[..., 3:4] / 255.0
    n = dst.shape[2]
    dst[dy0:dy1, dx0:dx1] = np.clip(s[..., :n] + d * inv + 0.5, 0, 255).astype(np.uint8)


def premultiply(bgra: np.ndarray) -> np.ndarray:
    a = bgra[..., 3:4].astype(np.float32) / 255.0
    out = bgra.copy()
    out[..., :3] = (bgra[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)
    return out


def blit_sprite(dst: np.ndarray, sprite: np.ndarray, center, scale: float, angle_deg: float) -> None:
    """Draw a premultiplied BGRA sprite scaled + rotated (CCW degrees) centred at `center`."""
    h, w = sprite.shape[:2]
    if scale <= 0:
        return
    if scale < 0.75:   # pre-shrink with area filter to avoid aliasing
        nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
        sprite = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA)
        scale *= w / nw
        h, w = nh, nw
    size = int(math.ceil(max(h, w) * scale * 1.42)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, scale)
    M[0, 2] += size / 2 - w / 2
    M[1, 2] += size / 2 - h / 2
    warped = cv2.warpAffine(sprite, M, (size, size), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    paste_premult(dst, warped, center[0], center[1])


# =============================================================================
# Style
# =============================================================================
KNOWN_EFFECTS = ("pixelate", "grain", "bw", "duotone", "blur", "posterize",
                 "tint", "contrast", "saturation", "vignette", "sketch")
KNOWN_DECOR = ("barcode", "label", "sparkles", "text", "advisory", "scribbles", "stamp")
BASE_LAYER_DECOR = ("scribbles", "stamp")          # drawn under the live slot by default


@dataclass
class Style:
    """One cover look. Built-ins and covers.json entries both end up as this."""
    name: str
    mode: str = "window"                         # "window" | "cutout"
    background: tuple = ((32, 32, 32),)          # 1 colour, or 2 = vertical gradient (BGR)
    image: Optional[np.ndarray] = None           # BGR or BGRA, resized to the cover
    slot: tuple = (0.0, 0.0, 1.0, 1.0)           # normalised live area inside the cover
    slot_border: Optional[BGR] = None
    slot_border_width: float = 0.012             # fraction of cover width
    effects: list = field(default_factory=list)
    pixel_blocks: int = 16
    grain: float = 18.0
    duotone: tuple = ((60, 20, 30), (200, 235, 255))
    blur_radius: int = 6
    levels: int = 4
    tint: BGR = (180, 160, 255)
    tint_strength: float = 0.25
    contrast: float = 1.0
    brightness: float = 0.0
    saturation: float = 1.0
    vignette: float = 0.5
    sketch_blur: int = 21
    texture: float = 0.0                         # static grain baked into the background
    title: Optional[str] = None
    title_color: BGR = (255, 255, 255)
    title_pos: tuple = (0.5, 0.1)
    title_size: float = 0.08                     # ink height, fraction of cover height
    title_width: Optional[float] = None          # if set: ink width, fraction of cover width
    title_font: int = cv2.FONT_HERSHEY_DUPLEX    # Hershey fallback
    title_font_file: Optional[Path] = None       # TrueType font (preferred)
    title_font_style: Optional[str] = None       # face inside a .ttc, e.g. "Bold Italic"
    title_tracking: float = 0.0                  # extra letter spacing, fraction of font size
    title_shadow: Optional[BGR] = None
    title_shadow_offset: tuple = (0.04, 0.05)    # fraction of ink height
    overlay: Optional[np.ndarray] = None         # BGRA, drawn on top of everything
    aspect: Optional[float] = None               # w/h, fitted inside the hand box
    decor: list = field(default_factory=list)    # barcode/label/sparkles/text/advisory/scribbles/stamp
    face_layout: list = field(default_factory=list)       # face stickers (see make_face_layout)
    face_text_sprite: Optional[np.ndarray] = None         # e.g. letter tiles on the lip
    source: str = "built-in"

    def __post_init__(self) -> None:
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
        c0, c1 = (np.array(c, np.float32) for c in self.duotone)
        self.duo_lut = np.clip(c0 * (1 - t) + c1 * t + 0.5, 0, 255).astype(np.uint8)   # (256, 3)
        n = max(2, int(self.levels))
        step = 255.0 / (n - 1)
        self.post_lut = np.round(np.round(np.arange(256) / step) * step).clip(0, 255).astype(np.uint8)
        v = np.arange(256, dtype=np.float32)
        s = float(np.clip(self.tint_strength, 0, 1))
        self.tint_lut = np.clip(v[:, None] * (1 - s) + np.array(self.tint, np.float32) * s + 0.5,
                                0, 255).astype(np.uint8).reshape(1, 256, 3)
        self.contrast_lut = np.clip((v - 128) * self.contrast + 128 + self.brightness + 0.5,
                                    0, 255).astype(np.uint8)
        self.vig_cache: dict = {}


def _parse_colours(value, what: str, n_max: int = 2) -> tuple:
    if isinstance(value, str):
        return (hex_to_bgr(value),)
    if isinstance(value, (list, tuple)) and value:
        if len(value) > n_max:
            warn(f"{what}: only the first {n_max} colours are used")
        return tuple(hex_to_bgr(v) for v in value[:n_max])
    raise ValueError(f"{what}: expected '#hex' or a list of '#hex'")


def _floats(value, n: int, what: str) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{what}: expected a list of {n} numbers")
    return tuple(float(v) for v in value)


def load_image(path: Path) -> Optional[np.ndarray]:
    """Read an image as uint8 BGR or BGRA. None (with a warning) if missing/unreadable."""
    if not path.is_file():
        warn(f"missing file: {path}")
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        warn(f"could not read image: {path}")
        return None
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return img


def _font_or_warn(spec, base_dir: Optional[Path], where: str) -> Optional[Path]:
    if PILImage is None:
        warn_once("Pillow is not installed (pip install pillow): TrueType fonts fall back to OpenCV's font")
        return None
    p = resolve_font(spec, base_dir)
    if p is None:
        warn(f"{where}: font {spec!r} not found, using OpenCV's built-in font")
    return p


def _parse_decor(items, where: str, base_dir: Optional[Path]) -> list:
    out = []
    for d in items or []:
        if not isinstance(d, dict) or d.get("type") not in KNOWN_DECOR:
            warn(f"{where}: unknown decor {d!r} ignored (known: {', '.join(KNOWN_DECOR)})")
            continue
        d = dict(d)
        for key in ("color", "bg"):
            if key in d:
                d[key] = hex_to_bgr(d[key])
        if "colors" in d:
            d["colors"] = [hex_to_bgr(c) for c in d["colors"]]
        font = d.get("font")
        if d["type"] == "text" and font and not (isinstance(font, str) and font.lower() in FONTS):
            d["_font_path"] = _font_or_warn(d["font"], base_dir, where)
        d.setdefault("layer", "base" if d["type"] in BASE_LAYER_DECOR else "top")
        out.append(d)
    return out


def parse_style(d: dict, base_dir: Optional[Path], source: str = "built-in") -> Optional[Style]:
    """Turn one JSON-ish dict into a Style. Returns None (with a warning) if unusable."""
    name = str(d.get("name") or "untitled")
    where = f"style '{name}' ({source})"
    try:
        kw: dict = {"name": name, "source": source}

        mode = str(d.get("mode", "window")).lower()
        if mode not in ("window", "cutout"):
            warn(f"{where}: unknown mode {mode!r}, using 'window'")
            mode = "window"
        kw["mode"] = mode

        if "background" in d:
            kw["background"] = _parse_colours(d["background"], f"{where} background")

        for key in ("image", "overlay"):
            if d.get(key):
                p = Path(d[key])
                if not p.is_absolute():
                    p = (base_dir or ROOT) / p
                img = load_image(p)
                if img is None:
                    warn(f"{where}: skipped because its {key} file is missing")
                    return None
                if key == "overlay" and img.shape[2] != 4:
                    warn(f"{where}: overlay has no alpha channel; it will cover the whole cover")
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                kw[key] = img

        if "slot" in d:
            sx, sy, sw, sh = _floats(d["slot"], 4, f"{where} slot")
            sx, sy = min(max(sx, 0.0), 1.0), min(max(sy, 0.0), 1.0)
            sw, sh = min(max(sw, 0.0), 1.0 - sx), min(max(sh, 0.0), 1.0 - sy)
            if sw <= 0 or sh <= 0:
                raise ValueError("slot has zero size")
            kw["slot"] = (sx, sy, sw, sh)
        if d.get("slot_border"):
            kw["slot_border"] = hex_to_bgr(d["slot_border"])
        if "slot_border_width" in d:
            kw["slot_border_width"] = max(0.0, float(d["slot_border_width"]))

        eff = d.get("effect", d.get("effects", []))
        if isinstance(eff, str):
            eff = [eff]
        effects = []
        for e in eff or []:
            e = str(e).lower()
            if e in KNOWN_EFFECTS:
                effects.append(e)
            else:
                warn(f"{where}: unknown effect {e!r} ignored (known: {', '.join(KNOWN_EFFECTS)})")
        kw["effects"] = effects
        if "pixel_blocks" in d:
            kw["pixel_blocks"] = max(1, int(d["pixel_blocks"]))
        if "grain" in d:
            kw["grain"] = max(0.0, float(d["grain"]))
        if "duotone" in d:
            cols = _parse_colours(d["duotone"], f"{where} duotone")
            if len(cols) != 2:
                raise ValueError("duotone needs two colours")
            kw["duotone"] = cols
        if "blur_radius" in d:
            kw["blur_radius"] = max(1, int(d["blur_radius"]))
        if "levels" in d:
            kw["levels"] = max(2, int(d["levels"]))
        if "tint" in d:
            kw["tint"] = hex_to_bgr(d["tint"])
        for key, lo, hi in (("tint_strength", 0.0, 1.0), ("contrast", 0.0, 5.0), ("brightness", -255.0, 255.0),
                            ("saturation", 0.0, 4.0), ("vignette", 0.0, 1.0), ("texture", 0.0, 255.0)):
            if key in d:
                kw[key] = min(max(float(d[key]), lo), hi)
        if "sketch_blur" in d:
            kw["sketch_blur"] = max(3, int(d["sketch_blur"]) | 1)

        if d.get("title"):
            kw["title"] = str(d["title"])
        if "title_color" in d:
            kw["title_color"] = hex_to_bgr(d["title_color"])
        if "title_pos" in d:
            kw["title_pos"] = _floats(d["title_pos"], 2, f"{where} title_pos")
        if "title_size" in d:
            kw["title_size"] = max(0.0, float(d["title_size"]))
        if d.get("title_width"):
            kw["title_width"] = max(0.01, float(d["title_width"]))
        if "title_font" in d:
            f = d["title_font"]
            if isinstance(f, str) and f.lower() in FONTS:
                kw["title_font"] = FONTS[f.lower()]
            else:
                kw["title_font_file"] = _font_or_warn(f, base_dir, where)
        if d.get("title_font_style"):
            kw["title_font_style"] = str(d["title_font_style"])
        if "title_tracking" in d:
            kw["title_tracking"] = float(d["title_tracking"])
        if d.get("title_shadow"):
            kw["title_shadow"] = hex_to_bgr(d["title_shadow"])
        if "title_shadow_offset" in d:
            kw["title_shadow_offset"] = _floats(d["title_shadow_offset"], 2, f"{where} title_shadow_offset")

        if d.get("aspect") is not None:
            a = float(d["aspect"])
            kw["aspect"] = a if a > 0 else None
        kw["decor"] = _parse_decor(d.get("decor"), where, base_dir)

        fs = d.get("face_stickers")
        if fs:
            cfg = fs if isinstance(fs, dict) else {}
            kw["face_layout"] = make_face_layout(cfg)
            if cfg.get("lip_text"):
                kw["face_text_sprite"] = make_text_sticker(str(cfg["lip_text"]))
        return Style(**kw)
    except (ValueError, TypeError, KeyError) as e:
        warn(f"{where}: {e} -> skipped")
        return None


# Original built-in looks (no real album artwork). Same schema as covers.json.
BUILTIN_STYLES: list[dict] = [
    {   # off-white paper card, grainy photo window, lowercase title, barcode + tag
        "name": "Paper Window",
        "background": "#E8E5DE", "texture": 9,
        "slot": [0.18, 0.17, 0.64, 0.64],
        "effect": ["grain"], "grain": 12,
        "title": "afterglow", "title_color": "#111111", "title_pos": [0.5, 0.085], "title_size": 0.075,
        "decor": [
            {"type": "barcode", "pos": [0.40, 0.905], "size": [0.16, 0.07]},
            {"type": "label", "text": "VOL. 01", "pos": [0.62, 0.905], "size": 0.032,
             "color": "#FFFFFF", "bg": "#111111"},
        ],
    },
    {   # pixelated portrait in a gold frame on a crimson field
        "name": "Pixel Frame",
        "background": "#D21F3C",
        "slot": [0.33, 0.2, 0.36, 0.58], "slot_border": "#E0A23B", "slot_border_width": 0.012,
        "effect": "pixelate", "pixel_blocks": 11,
        "decor": [{"type": "label", "text": "SIDE B", "pos": [0.9, 0.93], "size": 0.03,
                   "color": "#FFFFFF", "bg": "#111111"}],
    },
    {   # person cut out onto flat lilac, with sparkle stickers
        "name": "Lilac Cutout",
        "mode": "cutout", "background": "#7D6FD6", "aspect": 1.0,
        "title": "soft focus", "title_color": "#FFFFFF", "title_pos": [0.5, 0.92], "title_size": 0.055,
        "decor": [{"type": "sparkles", "count": 16, "area": [0.05, 0.05, 0.9, 0.35], "size": 0.035,
                   "seed": 7, "colors": ["#FFE66D", "#FF8FAB", "#B8F2E6", "#FFFFFF"]}],
    },
    {   # full-bleed duotone with grain and a caps title
        "name": "Dusk Duotone",
        "effect": ["duotone", "grain"], "duotone": ["#1B1B3A", "#F4A261"], "grain": 10,
        "title": "NIGHT DRIVE", "title_color": "#F4F1DE", "title_pos": [0.5, 0.88], "title_size": 0.08,
    },
    {   # posterized cutout on a hazy blue gradient
        "name": "Haze Cutout",
        "mode": "cutout", "background": ["#3F5E8C", "#DCE1E8"], "texture": 16,
        "effect": ["posterize", "grain"], "levels": 4, "grain": 8,
        "title": "static weather", "title_color": "#0E1726", "title_pos": [0.5, 0.08], "title_size": 0.06,
    },
]


def load_styles(json_path: Optional[Path], only_custom: bool = False) -> list[Style]:
    """covers.json styles first (in file order), then the built-ins."""
    custom: list[Style] = []
    if json_path is not None:
        if not json_path.is_file():
            warn(f"styles file not found: {json_path}")
        else:
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                warn(f"could not parse {json_path}: {e}")
                data = []
            entries = data.get("styles", []) if isinstance(data, dict) else data
            if not isinstance(entries, list):
                warn(f"{json_path}: expected a list of styles (or {{\"styles\": [...]}})")
                entries = []
            for d in entries:
                if not isinstance(d, dict):
                    warn(f"{json_path}: ignoring non-object entry {d!r}")
                    continue
                s = parse_style(d, json_path.parent, source=json_path.name)
                if s is not None:
                    custom.append(s)
    if only_custom:
        if custom:
            return custom
        warn("--only-custom given but no custom styles loaded; using the built-ins")
    builtins = [s for s in (parse_style(d, None) for d in BUILTIN_STYLES) if s is not None]
    return custom + builtins


# =============================================================================
# effects
# =============================================================================
def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _vignette_mask(style: Style, h: int, w: int) -> np.ndarray:
    key = (h, w)
    m = style.vig_cache.get(key)
    if m is None:
        yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        r2 = np.clip((xx * xx + yy * yy) / 2.0, 0, 1)
        m = (1.0 - style.vignette * r2 ** 1.3)[..., None].astype(np.float32)
        style.vig_cache[key] = m
    return m


def apply_effects(img: np.ndarray, style: Style) -> np.ndarray:
    """Apply the style's effect chain to a BGR uint8 image (returns a new array)."""
    out = img
    for eff in style.effects:
        h, w = out.shape[:2]
        if h == 0 or w == 0:
            break
        if eff == "pixelate":
            bx = max(1, min(w, int(style.pixel_blocks)))
            by = max(1, min(h, int(round(bx * h / w))))
            small = cv2.resize(out, (bx, by), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        elif eff == "bw":
            out = cv2.cvtColor(to_gray(out), cv2.COLOR_GRAY2BGR)
        elif eff == "duotone":
            out = style.duo_lut[to_gray(out)]
        elif eff == "posterize":
            out = cv2.LUT(out, style.post_lut)
        elif eff == "blur":
            k = 2 * int(style.blur_radius) + 1
            out = cv2.GaussianBlur(out, (k, k), 0)
        elif eff == "grain" and style.grain > 0:
            out = add_grain(out, style.grain)
        elif eff == "tint":
            out = cv2.LUT(out, style.tint_lut)
        elif eff == "contrast":
            out = cv2.LUT(out, style.contrast_lut)
        elif eff == "saturation":
            gray = cv2.cvtColor(to_gray(out), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, style.saturation, gray, 1.0 - style.saturation, 0)
        elif eff == "vignette":
            out = (out.astype(np.float32) * _vignette_mask(style, h, w)).astype(np.uint8)
        elif eff == "sketch":   # pencil drawing: colour-dodge of the gray image with its blurred negative
            gray = to_gray(out)
            k = int(style.sketch_blur) | 1
            blur = cv2.GaussianBlur(255 - gray, (k, k), 0)
            out = cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)
    if out is img:
        out = img.copy()
    return out


def add_grain(img: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.empty(img.shape[:2], np.int16)
    cv2.randn(noise, 0, float(sigma))
    return np.clip(img.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)


def mask_to_alpha(mask: np.ndarray) -> np.ndarray:
    """Person confidence -> soft alpha (h, w, 1), slightly tightened + feathered."""
    a = np.clip((mask.astype(np.float32) - 0.3) * 2.5, 0.0, 1.0)
    if min(a.shape[:2]) >= 5:
        a = cv2.GaussianBlur(a, (5, 5), 0)
    return a[..., None]


# =============================================================================
# decor (vector bits drawn onto a premultiplied BGRA canvas)
# =============================================================================
def _pm(color: BGR, alpha: float = 1.0) -> tuple:
    """Premultiplied BGRA tuple for cv2 drawing on a premultiplied canvas."""
    return (color[0] * alpha, color[1] * alpha, color[2] * alpha, 255 * alpha)


def _draw_text_any(canvas: np.ndarray, text: str, center, ink_h: float, color: BGR, *,
                   font_path: Optional[Path] = None, font_style: Optional[str] = None,
                   ink_w: Optional[float] = None, max_w: Optional[float] = None,
                   tracking: float = 0.0, shadow: Optional[BGR] = None, shadow_offset=(0.04, 0.05),
                   hershey: int = cv2.FONT_HERSHEY_DUPLEX) -> None:
    """TrueType text if a font file is available, else OpenCV Hershey text."""
    if font_path is not None and PILImage is not None:
        img = render_text(text, font_path, font_style, color, ink_h=ink_h, ink_w=ink_w, max_w=max_w,
                          tracking=tracking, shadow=shadow, shadow_offset=shadow_offset)
        if img is not None:
            paste_premult(canvas, img, center[0], center[1])
        return
    if shadow is not None:
        off = (center[0] + shadow_offset[0] * ink_h, center[1] + shadow_offset[1] * ink_h)
        draw_text_fit(canvas, text, off, ink_h, max_w or ink_w or 1e9, _pm(shadow), hershey)
    draw_text_fit(canvas, text, center, ink_h, max_w or ink_w or 1e9, _pm(color), hershey)


def _draw_advisory(canvas: np.ndarray, d: dict, w: int, h: int) -> None:
    """Black/white explicit-content style label."""
    lw = max(30, int(float(d.get("size", 0.1)) * w))
    lh = max(18, int(lw * 0.62))
    cx, cy = d.get("pos", [0.9, 0.92])
    block = np.zeros((lh, lw, 4), np.uint8)
    block[:] = (0, 0, 0, 255)
    m = max(1, lw // 28)
    block[int(lh * 0.30):int(lh * 0.73), m:lw - m] = (255, 255, 255, 255)
    font = advisory_font()
    fpath, fstyle = font if font else (None, None)
    white, black = (255, 255, 255), (0, 0, 0)
    for text, col, y, iw in (("PARENTAL", white, 0.155, 0.70), ("ADVISORY", black, 0.515, 0.86),
                             ("EXPLICIT CONTENT", white, 0.865, 0.80)):
        ih = lh * (0.30 if text == "ADVISORY" else 0.13)
        _draw_text_any(block, text, (lw / 2, lh * y), ih, col, font_path=fpath, font_style=fstyle,
                       ink_w=None, max_w=lw * iw)
    paste_premult(canvas, block, cx * w, cy * h)


def _draw_scribbles(canvas: np.ndarray, d: dict, w: int, h: int) -> None:
    """Faint cursive-looking handwriting lines (prolate trochoids), like an old letter."""
    rng = np.random.default_rng(d.get("seed", 5))
    ax, ay, aw, ah = d.get("area", [0.02, 0.02, 0.96, 0.96])
    rows = max(1, int(d.get("rows", 16)))
    col = _pm(d.get("color", (70, 70, 80)), float(d.get("opacity", 0.28)))
    line_h = ah * h / rows
    a = line_h * 0.055
    thick = max(1, int(round(line_h * 0.045)))
    for r in range(rows):
        base_y = ay * h + (r + 0.6) * line_h
        x = ax * w + rng.random() * line_h
        slope = rng.uniform(-0.04, 0.04)
        x_end = (ax + aw) * w
        while x < x_end:
            n_letters = int(rng.integers(2, 9))
            heights = rng.uniform(0.08, 0.24, n_letters) * line_h
            heights[rng.random(n_letters) < 0.3] *= rng.uniform(1.8, 3.0)    # ascenders / capitals
            widths = rng.uniform(0.5, 1.7, n_letters)                       # letter widths vary
            loopy = rng.uniform(0.2, 0.75, n_letters)                       # how loopy each letter is
            t = np.linspace(0, n_letters * 2 * math.pi, n_letters * 16)
            li = np.minimum((t / (2 * math.pi)).astype(int), n_letters - 1)
            b = heights[li]
            adv = np.concatenate([[0.0], np.cumsum(a * widths[li][1:] * np.diff(t))])
            jitter = np.cumsum(rng.normal(0, line_h * 0.004, len(t)))       # shaky hand
            py = base_y - b * (1 - np.cos(t)) * 0.5 + jitter
            px = x + adv - b * loopy[li] * np.sin(t) + (base_y - py) * 0.3  # slanted
            py = py + slope * (px - ax * w)
            pts = np.stack([px, py], 1).astype(np.int32)
            cv2.polylines(canvas, [pts], False, col, thick, cv2.LINE_AA)
            x = float(px[-1]) + line_h * rng.uniform(0.25, 0.9)


def _draw_stamp(canvas: np.ndarray, d: dict, w: int, h: int) -> None:
    """Faded postmark: double ring + wavy cancellation lines."""
    cx, cy = d.get("pos", [0.15, 0.8])
    r = float(d.get("size", 0.09)) * w
    col = _pm(d.get("color", (60, 60, 70)), float(d.get("opacity", 0.3)))
    th = max(1, int(r * 0.035))
    c = (int(cx * w), int(cy * h))
    cv2.circle(canvas, c, int(r), col, th, cv2.LINE_AA)
    cv2.circle(canvas, c, int(r * 0.72), col, th, cv2.LINE_AA)
    for k in range(4):
        xs = np.linspace(c[0] + r * 1.1, c[0] + r * 3.2, 40)
        ys = c[1] - r * 0.5 + k * r * 0.33 + np.sin(xs / (r * 0.18)) * r * 0.07
        cv2.polylines(canvas, [np.stack([xs, ys], 1).astype(np.int32)], False, col, th, cv2.LINE_AA)
    if d.get("text"):
        draw_text_fit(canvas, str(d["text"]), c, r * 0.22, r * 1.2, col, cv2.FONT_HERSHEY_SIMPLEX, 1.0)


def _draw_decor(canvas: np.ndarray, d: dict, w: int, h: int) -> None:
    kind = d["type"]
    if kind == "barcode":
        cx, cy = d.get("pos", [0.5, 0.9])
        bw, bh = d.get("size", [0.16, 0.07])
        pw, ph = max(8, int(bw * w)), max(6, int(bh * h))
        x0, y0 = int(cx * w - pw / 2), int(cy * h - ph / 2)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (255, 255, 255, 255), -1)
        rng = np.random.default_rng(d.get("seed", 42))
        x = x0 + max(2, pw // 14)
        end = x0 + pw - max(2, pw // 14)
        digits = d.get("digits")
        bar_h = int(ph * (0.68 if digits else 0.78))
        unit = max(1, pw // 70)
        while x < end:
            bwid = unit * int(rng.integers(1, 4))
            if rng.random() < 0.62:
                cv2.rectangle(canvas, (x, y0 + 2), (min(x + bwid - 1, end), y0 + 2 + bar_h),
                              (0, 0, 0, 255), -1)
            x += bwid
        if digits:
            draw_text_fit(canvas, str(digits), (x0 + pw / 2, y0 + ph * 0.86), ph * 0.13, pw * 0.92,
                          (0, 0, 0, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.8)
    elif kind == "label":
        cx, cy = d.get("pos", [0.85, 0.92])
        size = float(d.get("size", 0.03)) * h
        text = str(d.get("text", "LABEL"))
        col, bg = d.get("color", (255, 255, 255)), d.get("bg", (0, 0, 0))
        font = cv2.FONT_HERSHEY_DUPLEX
        (_, th1), _ = cv2.getTextSize(text, font, 1.0, 1)
        scale = size / max(th1, 1)
        thick = max(1, int(round(scale * 1.3)))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pad = max(2, int(th * 0.45))
        x0, y0 = int(cx * w - tw / 2 - pad), int(cy * h - th / 2 - pad)
        cv2.rectangle(canvas, (x0, y0), (x0 + tw + 2 * pad, y0 + th + 2 * pad), (*bg, 255), -1)
        cv2.putText(canvas, text, (x0 + pad, y0 + pad + th), font, scale, (*col, 255), thick, cv2.LINE_AA)
    elif kind == "sparkles":
        ax, ay, aw, ah = d.get("area", [0, 0, 1, 1])
        rng = np.random.default_rng(d.get("seed", 1))
        colors = d.get("colors") or [(255, 255, 255)]
        base = max(3.0, float(d.get("size", 0.03)) * w)
        for i in range(int(d.get("count", 12))):
            px = int((ax + rng.random() * aw) * w)
            py = int((ay + rng.random() * ah) * h)
            r = base * (0.5 + rng.random())
            col = (*colors[i % len(colors)], 255)
            if rng.random() < 0.5:   # 4-point star
                s = r * 0.28
                pts = np.array([[px, py - r], [px + s, py - s], [px + r, py], [px + s, py + s],
                                [px, py + r], [px - s, py + s], [px - r, py], [px - s, py - s]], np.int32)
                cv2.fillPoly(canvas, [pts], col, cv2.LINE_AA)
            else:                    # dot
                cv2.circle(canvas, (px, py), max(2, int(r * 0.45)), col, -1, cv2.LINE_AA)
    elif kind == "text":
        cx, cy = d.get("pos", [0.5, 0.5])
        _draw_text_any(canvas, str(d.get("text", "")), (cx * w, cy * h), float(d.get("size", 0.05)) * h,
                       d.get("color", (255, 255, 255)), font_path=d.get("_font_path"),
                       font_style=d.get("font_style"),
                       ink_w=float(d["width"]) * w if d.get("width") else None, max_w=0.95 * w,
                       tracking=float(d.get("tracking", 0.0)),
                       shadow=d.get("shadow") and hex_to_bgr(d["shadow"]),
                       hershey=FONTS.get(str(d.get("font", "duplex")).lower(), cv2.FONT_HERSHEY_DUPLEX))
    elif kind == "advisory":
        _draw_advisory(canvas, d, w, h)
    elif kind == "scribbles":
        _draw_scribbles(canvas, d, w, h)
    elif kind == "stamp":
        _draw_stamp(canvas, d, w, h)


# =============================================================================
# face stickers
# =============================================================================
# MediaPipe face-mesh landmark ids (478-point model) for the areas stickers go on.
FACE_REGIONS = {
    "forehead": [10, 151, 9, 108, 337, 109, 338, 67, 297, 69, 299, 104, 333, 103, 332, 107, 336],
    "cheeks": [50, 280, 101, 330, 118, 347, 117, 346, 123, 352, 205, 425, 187, 411, 36, 266,
               116, 345, 111, 340, 147, 376, 100, 329],
    "temples": [21, 251, 54, 284, 162, 389, 139, 368, 70, 300, 226, 446],
}
FACE_REGION_WEIGHTS = {"forehead": 0.42, "cheeks": 0.44, "temples": 0.14}
LM_FACE_LEFT, LM_FACE_RIGHT = 234, 454          # face width
LM_EYE_A, LM_EYE_B = 33, 263                    # roll
LM_LIP_BOTTOM = 17


def _die_cut(canvas: np.ndarray, outline_px: int) -> np.ndarray:
    """Add a white sticker border around the drawn shape (straight BGRA), return premultiplied."""
    shape = canvas[..., 3] > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outline_px + 1, 2 * outline_px + 1))
    border = cv2.dilate(shape.astype(np.uint8), k).astype(bool) & ~shape
    out = canvas.copy()
    out[border] = (255, 255, 255, 255)
    soft = cv2.GaussianBlur(out[..., 3], (3, 3), 0)          # slightly soften the cut edge
    out[..., 3] = np.maximum(soft, out[..., 3] * (soft > 250))
    return premultiply(out)


@lru_cache(maxsize=1)
def sticker_sprites(px: int = 96) -> tuple:
    """(icons, gems): lists of premultiplied BGRA sprites, drawn procedurally."""
    def blank():
        return np.zeros((px, px, 4), np.uint8)

    c = px / 2
    r = px * 0.36
    icons, gems = [], []

    def star(col):
        im = blank()
        pts = [(c + (r if i % 2 == 0 else r * 0.45) * math.sin(i * math.pi / 5),
                c - (r if i % 2 == 0 else r * 0.45) * math.cos(i * math.pi / 5)) for i in range(10)]
        cv2.fillPoly(im, [np.array(pts, np.int32)], (*col, 255), cv2.LINE_AA)
        cv2.circle(im, (int(c - r * 0.15), int(c - r * 0.2)), max(1, int(r * 0.12)), (255, 255, 255, 255), -1, cv2.LINE_AA)
        return im

    def heart(col):
        im = blank()
        t = np.linspace(0, 2 * math.pi, 80)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        pts = np.stack([c + x * r / 17, c + y * r / 17 + r * 0.05], 1).astype(np.int32)
        cv2.fillPoly(im, [pts], (*col, 255), cv2.LINE_AA)
        cv2.ellipse(im, (int(c - r * 0.4), int(c - r * 0.35)), (max(1, int(r * 0.15)), max(1, int(r * 0.08))),
                    -40, 0, 360, (255, 255, 255, 255), -1, cv2.LINE_AA)
        return im

    def butterfly(col, col2):
        im = blank()
        for sx in (-1, 1):
            cv2.ellipse(im, (int(c + sx * r * 0.48), int(c - r * 0.3)), (int(r * 0.5), int(r * 0.42)),
                        sx * 25, 0, 360, (*col, 255), -1, cv2.LINE_AA)
            cv2.ellipse(im, (int(c + sx * r * 0.4), int(c + r * 0.38)), (int(r * 0.36), int(r * 0.3)),
                        -sx * 25, 0, 360, (*col2, 255), -1, cv2.LINE_AA)
            cv2.circle(im, (int(c + sx * r * 0.55), int(c - r * 0.35)), max(1, int(r * 0.13)),
                       (255, 255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(im, (int(c), int(c - r * 0.6)), (int(c), int(c + r * 0.6)), (40, 30, 30, 255),
                 max(2, int(r * 0.14)), cv2.LINE_AA)
        return im

    def flower(petal, centre):
        im = blank()
        for i in range(5):
            a = i * 2 * math.pi / 5
            cv2.circle(im, (int(c + r * 0.55 * math.sin(a)), int(c - r * 0.55 * math.cos(a))),
                       int(r * 0.42), (*petal, 255), -1, cv2.LINE_AA)
        cv2.circle(im, (int(c), int(c)), int(r * 0.33), (*centre, 255), -1, cv2.LINE_AA)
        return im

    def smiley():
        im = blank()
        cv2.circle(im, (int(c), int(c)), int(r), (40, 215, 255, 255), -1, cv2.LINE_AA)
        for sx in (-1, 1):
            cv2.ellipse(im, (int(c + sx * r * 0.35), int(c - r * 0.25)), (max(1, int(r * 0.1)), max(1, int(r * 0.2))),
                        0, 0, 360, (20, 20, 20, 255), -1, cv2.LINE_AA)
        cv2.ellipse(im, (int(c), int(c + r * 0.1)), (int(r * 0.55), int(r * 0.45)), 0, 20, 160,
                    (20, 20, 20, 255), max(2, int(r * 0.12)), cv2.LINE_AA)
        return im

    def gem(col):
        im = blank()
        cv2.circle(im, (int(c), int(c)), int(r), (*col, 255), -1, cv2.LINE_AA)
        dark = tuple(int(v * 0.6) for v in col)
        cv2.circle(im, (int(c), int(c)), int(r), (*dark, 255), max(2, int(r * 0.14)), cv2.LINE_AA)
        light = tuple(min(255, int(v + (255 - v) * 0.55)) for v in col)
        cv2.circle(im, (int(c + r * 0.12), int(c + r * 0.12)), int(r * 0.5), (*light, 255), -1, cv2.LINE_AA)
        cv2.circle(im, (int(c - r * 0.35), int(c - r * 0.35)), max(1, int(r * 0.2)), (255, 255, 255, 255), -1,
                   cv2.LINE_AA)
        return im

    o = max(2, int(px * 0.05))
    icons += [_die_cut(star((63, 210, 255)), o), _die_cut(heart((143, 93, 255)), o),
              _die_cut(butterfly((255, 150, 77), (255, 205, 150)), o),
              _die_cut(flower((200, 120, 255), (109, 230, 255)), o),
              _die_cut(flower((90, 160, 255), (255, 255, 255)), o), _die_cut(smiley(), o),
              _die_cut(heart((80, 80, 235)), o), _die_cut(butterfly((214, 93, 155), (245, 160, 220)), o)]
    for col in [(229, 93, 155), (249, 187, 0), (181, 91, 241), (212, 245, 0), (60, 60, 230),
                (255, 220, 120), (80, 200, 255)]:
        gems.append(premultiply(gem(col)))
    return icons, gems


def make_face_layout(cfg: dict) -> list:
    """Seeded sticker placement in face-relative coordinates.
    Each item: (landmark_id, (dx, dy) in face widths, sprite_kind, sprite_idx, size in face widths, angle)."""
    rng = np.random.default_rng(int(cfg.get("seed", 4)))
    count = int(cfg.get("count", 26))
    icon_ratio = float(cfg.get("icon_ratio", 0.38))
    scale = float(cfg.get("scale", 1.0))
    regions = list(FACE_REGION_WEIGHTS)
    p = np.array([FACE_REGION_WEIGHTS[k] for k in regions])
    icons, gems = sticker_sprites()
    layout = []
    for _ in range(count):
        region = regions[int(rng.choice(len(regions), p=p / p.sum()))]
        lm = int(rng.choice(FACE_REGIONS[region]))
        off = tuple(float(v) for v in rng.uniform(-0.04, 0.04, 2))
        if rng.random() < icon_ratio:
            item = (lm, off, "icon", int(rng.integers(len(icons))), float(rng.uniform(0.11, 0.16)) * scale,
                    float(rng.uniform(-35, 35)))
        else:
            item = (lm, off, "gem", int(rng.integers(len(gems))), float(rng.uniform(0.05, 0.08)) * scale,
                    float(rng.uniform(0, 360)))
        layout.append(item)
    return layout


def make_text_sticker(text: str, px: int = 64) -> np.ndarray:
    """Letter tiles (white square, black letter, each a little tilted) -> premultiplied BGRA strip."""
    rng = np.random.default_rng(len(text) * 7 + 1)
    pad = int(px * 0.3)
    strip = np.zeros((px + 2 * pad, int(len(text) * px * 0.92) + 2 * pad, 4), np.uint8)
    for i, ch in enumerate(text):
        tile = np.zeros((px, px, 4), np.uint8)
        cv2.rectangle(tile, (2, 2), (px - 3, px - 3), (250, 250, 250, 255), -1)
        cv2.rectangle(tile, (2, 2), (px - 3, px - 3), (120, 120, 120, 255), 1)
        draw_text_fit(tile, ch, (px / 2, px / 2), px * 0.55, px * 0.8, (20, 20, 20, 255),
                      cv2.FONT_HERSHEY_DUPLEX, 2.2)
        M = cv2.getRotationMatrix2D((px / 2, px / 2), float(rng.uniform(-14, 14)), 1.0)
        tile = cv2.warpAffine(premultiply(tile), M, (px, px), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        paste_premult(strip, tile, pad + px / 2 + i * px * 0.92, pad + px / 2 + rng.uniform(-3, 3))
    return strip


def draw_face_stickers(region: np.ndarray, faces: Sequence[np.ndarray], origin, style: Style) -> None:
    """Draw the style's face stickers onto `region` (a BGR view whose top-left is `origin` on screen)."""
    icons, gems = sticker_sprites()
    ox, oy = origin
    for lm in faces:
        if len(lm) <= max(LM_FACE_RIGHT, LM_EYE_B):
            continue
        fw = float(np.linalg.norm(lm[LM_FACE_RIGHT] - lm[LM_FACE_LEFT]))
        if fw < 12:
            continue
        v = lm[LM_EYE_B] - lm[LM_EYE_A]
        if v[0] < 0:                               # mirrored feed: eye order flips
            v = -v
        roll = math.atan2(float(v[1]), float(v[0]))
        cr, sr = math.cos(roll), math.sin(roll)
        for idx, (dx, dy), kind, si, size, ang in style.face_layout:
            spr = icons[si] if kind == "icon" else gems[si]
            px = lm[idx][0] + (dx * cr - dy * sr) * fw - ox
            py = lm[idx][1] + (dx * sr + dy * cr) * fw - oy
            blit_sprite(region, spr, (px, py), size * fw / spr.shape[1], ang - math.degrees(roll))
        if style.face_text_sprite is not None:
            spr = style.face_text_sprite
            p = lm[LM_LIP_BOTTOM]
            blit_sprite(region, spr, (p[0] - sr * 0.05 * fw - ox, p[1] + cr * 0.05 * fw - oy),
                        0.4 * fw / spr.shape[1], -6 - math.degrees(roll))


# =============================================================================
# Sticker  (one placed cover)
# =============================================================================
def _composite_canvas_onto(base: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    a = canvas[..., 3:4].astype(np.float32) / 255.0
    return np.clip(canvas[..., :3].astype(np.float32) + base.astype(np.float32) * (1 - a) + 0.5,
                   0, 255).astype(np.uint8)


def build_base(style: Style, w: int, h: int) -> np.ndarray:
    """Static background of a cover (colour/gradient + image + base decor + texture), BGR uint8."""
    cols = style.background
    if len(cols) >= 2:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        c0, c1 = np.array(cols[0], np.float32), np.array(cols[1], np.float32)
        base = np.broadcast_to(c0 * (1 - t) + c1 * t, (h, w, 3)).astype(np.uint8)
    else:
        base = np.empty((h, w, 3), np.uint8)
        base[:] = cols[0]
    if style.image is not None:
        ih, iw = style.image.shape[:2]
        interp = cv2.INTER_AREA if (iw > w or ih > h) else cv2.INTER_LINEAR
        img = cv2.resize(style.image, (w, h), interpolation=interp)
        base = alpha_over_bgr(base, img) if img.shape[2] == 4 else img[..., :3].copy()
    under = [d for d in style.decor if d.get("layer") == "base"]
    if under:
        canvas = np.zeros((h, w, 4), np.uint8)
        for d in under:
            _draw_decor(canvas, d, w, h)
        base = _composite_canvas_onto(base, canvas)
    if style.texture > 0:
        base = add_grain(base, style.texture)
    return np.ascontiguousarray(base)


def build_top(style: Style, w: int, h: int, slot_px: Rect) -> np.ndarray:
    """Static layer drawn over the live content: border, decor, title, overlay. Premultiplied BGRA."""
    top = np.zeros((h, w, 4), np.uint8)
    sx, sy, sw, sh = slot_px
    if style.slot_border is not None and style.slot_border_width > 0:
        t = max(1, int(round(style.slot_border_width * w)))
        half = (t + 1) // 2
        cv2.rectangle(top, (sx - half, sy - half), (sx + sw - 1 + half, sy + sh - 1 + half),
                      (*style.slot_border, 255), t)
    for d in style.decor:
        if d.get("layer") != "base":
            _draw_decor(top, d, w, h)
    if style.title:
        cx, cy = style.title_pos
        _draw_text_any(top, style.title, (cx * w, cy * h), style.title_size * h, style.title_color,
                       font_path=style.title_font_file, font_style=style.title_font_style,
                       ink_w=style.title_width * w if style.title_width else None,
                       max_w=None if style.title_width else 0.9 * w,
                       tracking=style.title_tracking, shadow=style.title_shadow,
                       shadow_offset=style.title_shadow_offset, hershey=style.title_font)
    if style.overlay is not None:
        ov = cv2.resize(style.overlay, (w, h), interpolation=cv2.INTER_AREA)
        top = premult_over(top, ov)
    return top


class Sticker:
    """A placed cover. Static layers are cached at placement; only the slot is live."""

    def __init__(self, style: Style, rect: Rect):
        self.style = style
        self.rect = rect                       # already clamped to the frame
        x, y, w, h = rect
        self.slot_px = slot_to_px(style.slot, w, h)
        self.base = build_base(style, w, h)
        top = build_top(style, w, h, self.slot_px)
        ys, xs = np.nonzero(top[..., 3])
        if len(xs):
            bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            self.top_bbox: Optional[Rect] = (int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0))
            crop = top[by0:by1, bx0:bx1]
            self.top_rgb = crop[..., :3].astype(np.float32)
            self.top_inv_a = 1.0 - crop[..., 3:4].astype(np.float32) / 255.0
        else:
            self.top_bbox = None
        self.frozen = False
        self.frozen_patch: Optional[np.ndarray] = None
        self.last_patch: Optional[np.ndarray] = None

    @property
    def _live(self) -> bool:
        return not (self.frozen and self.frozen_patch is not None)

    @property
    def needs_mask(self) -> bool:
        return self.style.mode == "cutout" and self._live

    @property
    def needs_faces(self) -> bool:
        return bool(self.style.face_layout) and self._live

    def toggle_freeze(self) -> bool:
        self.frozen = not self.frozen
        self.frozen_patch = self.last_patch.copy() if (self.frozen and self.last_patch is not None) else None
        return self.frozen

    def compose(self, cam: np.ndarray, mask: Optional[np.ndarray],
                faces: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
        """Build this frame's cover patch from the raw camera frame (+ person mask, + face landmarks)."""
        x, y, w, h = self.rect
        sx, sy, sw, sh = self.slot_px
        patch = self.base.copy()
        cam_slot = cam[y + sy:y + sy + sh, x + sx:x + sx + sw]       # same screen position
        live = apply_effects(cam_slot, self.style)
        if self.style.mode == "cutout" and mask is not None:
            a = mask_to_alpha(mask[y + sy:y + sy + sh, x + sx:x + sx + sw])
            bg = patch[sy:sy + sh, sx:sx + sw].astype(np.float32)
            patch[sy:sy + sh, sx:sx + sw] = (live.astype(np.float32) * a + bg * (1.0 - a) + 0.5).astype(np.uint8)
        else:   # window mode (or cutout without a segmenter)
            patch[sy:sy + sh, sx:sx + sw] = live
        if faces and self.style.face_layout:
            draw_face_stickers(patch[sy:sy + sh, sx:sx + sw], faces, (x + sx, y + sy), self.style)
        if self.top_bbox is not None:
            bx, by, bw, bh = self.top_bbox
            region = patch[by:by + bh, bx:bx + bw].astype(np.float32)
            patch[by:by + bh, bx:bx + bw] = np.clip(self.top_rgb + region * self.top_inv_a + 0.5,
                                                    0, 255).astype(np.uint8)
        return patch

    def render(self, out: np.ndarray, cam: np.ndarray, mask: Optional[np.ndarray],
               faces: Optional[Sequence[np.ndarray]] = None) -> None:
        x, y, w, h = self.rect
        if self.frozen and self.frozen_patch is not None:
            out[y:y + h, x:x + w] = self.frozen_patch
            return
        patch = self.compose(cam, mask, faces)
        self.last_patch = patch
        if self.frozen:                 # frozen before it was ever drawn: capture now
            self.frozen_patch = patch.copy()
        out[y:y + h, x:x + w] = patch


# =============================================================================
# MediaPipe wrappers (Tasks API)
# =============================================================================
class _Timestamps:
    """Strictly increasing millisecond timestamps for *_for_video calls."""

    def __init__(self) -> None:
        self.last = -1

    def next(self, ts_ms: int) -> int:
        ts = max(int(ts_ms), self.last + 1)
        self.last = ts
        return ts


class HandTracker:
    def __init__(self, model_path: Path, num_hands: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._ts = _Timestamps()

    def detect(self, rgb: np.ndarray, ts_ms: int) -> list[np.ndarray]:
        """rgb: HxWx3 uint8 RGB. Returns a list of (21, 2) float32 arrays in pixels."""
        H, W = rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, self._ts.next(ts_ms))
        return [np.array([[p.x * W, p.y * H] for p in hand], np.float32) for hand in res.hand_landmarks]

    def close(self) -> None:
        self._lm.close()


class Segmenter:
    def __init__(self, model_path: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._seg = vision.ImageSegmenter.create_from_options(opts)
        self._ts = _Timestamps()
        self.invert = False

    def segment(self, rgb: np.ndarray, ts_ms: int) -> Optional[np.ndarray]:
        """Returns HxW float32 person confidence in [0, 1] (flipped if self.invert)."""
        H, W = rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._seg.segment_for_video(img, self._ts.next(ts_ms))
        masks = res.confidence_masks
        if not masks:
            return None
        if len(masks) == 1:          # selfie_segmenter: one channel = person
            m = np.array(masks[0].numpy_view(), np.float32)
        else:                        # multi-class models: category 0 = background
            m = 1.0 - np.array(masks[0].numpy_view(), np.float32)
        m = np.squeeze(m)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        return 1.0 - m if self.invert else m

    def close(self) -> None:
        self._seg.close()


class FaceTracker:
    """MediaPipe Tasks FaceLandmarker (VIDEO mode) -> 478 face-mesh points per face."""

    def __init__(self, model_path: Path, num_faces: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._fl = vision.FaceLandmarker.create_from_options(opts)
        self._ts = _Timestamps()

    def detect(self, rgb: np.ndarray, ts_ms: int) -> list[np.ndarray]:
        """Returns a list of (478, 2) float32 arrays in pixels."""
        H, W = rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._fl.detect_for_video(img, self._ts.next(ts_ms))
        return [np.array([[p.x * W, p.y * H] for p in face], np.float32) for face in res.face_landmarks]

    def close(self) -> None:
        self._fl.close()


# =============================================================================
# Gesture  (pure logic: landmarks in, box/click out)
# =============================================================================
@dataclass
class GestureState:
    hands: list                       # landmark arrays, sorted left -> right on screen
    corners: Optional[list] = None    # [(x, y), (x, y)] smoothed, slot 0 = left
    pinching: tuple = (False, False)
    box: Optional[Rect] = None        # x, y, w, h between the two corners (unclamped)
    box_valid: bool = False           # both sides >= MIN_BOX_PX
    click: bool = False
    hint: Optional[str] = None


class Gesture:
    PINCH_ON = 0.30
    PINCH_OFF = 0.45
    EMA_ALPHA = 0.5
    HOLD_FRAMES = 3
    COOLDOWN_S = 1.0

    def __init__(self, min_box: int = MIN_BOX_PX):
        self.min_box = min_box
        self.pinched = [False, False]
        self.smooth: list[Optional[np.ndarray]] = [None, None]
        self.streak = 0
        self.armed = True               # False after a click until the pinch is released
        self.last_click = -math.inf

    @staticmethod
    def pinch_ratio(lm: np.ndarray) -> float:
        scale = float(np.linalg.norm(lm[0] - lm[9]))     # wrist -> middle MCP
        if scale < 1e-6:
            return math.inf
        return float(np.linalg.norm(lm[4] - lm[8])) / scale

    @staticmethod
    def corner(lm: np.ndarray) -> np.ndarray:
        return (lm[4] + lm[8]) / 2.0                      # thumb tip / index tip midpoint

    def _reset_tracking(self) -> None:
        self.pinched = [False, False]
        self.smooth = [None, None]
        self.streak = 0

    def update(self, hands: Sequence[np.ndarray], now: float) -> GestureState:
        if len(hands) < 2:
            self._reset_tracking()
            return GestureState(hands=list(hands),
                                hint="show both hands" if len(hands) == 1 else None)

        hands = sorted(hands[:2], key=lambda lm: float(self.corner(lm)[0]))
        for i, lm in enumerate(hands):
            r = self.pinch_ratio(lm)
            if self.pinched[i]:
                if r > self.PINCH_OFF:
                    self.pinched[i] = False
            elif r < self.PINCH_ON:
                self.pinched[i] = True
            c = self.corner(lm).astype(np.float32)
            prev = self.smooth[i]
            self.smooth[i] = c if prev is None else self.EMA_ALPHA * c + (1 - self.EMA_ALPHA) * prev

        (x0, y0), (x1, y1) = self.smooth[0], self.smooth[1]
        box = (int(round(min(x0, x1))), int(round(min(y0, y1))),
               int(round(abs(x1 - x0))), int(round(abs(y1 - y0))))
        valid = box[2] >= self.min_box and box[3] >= self.min_box

        click = False
        if self.pinched[0] and self.pinched[1]:
            self.streak += 1
            if (self.armed and valid and self.streak >= self.HOLD_FRAMES
                    and now - self.last_click >= self.COOLDOWN_S):
                click = True
                self.armed = False
                self.last_click = now
        else:
            self.streak = 0
            self.armed = True

        return GestureState(hands=hands,
                            corners=[tuple(map(float, self.smooth[0])), tuple(map(float, self.smooth[1]))],
                            pinching=(self.pinched[0], self.pinched[1]),
                            box=box, box_valid=valid, click=click)


# =============================================================================
# App
# =============================================================================
GREEN = (60, 255, 60)
YELLOW = (0, 230, 255)
ORANGE = (0, 140, 255)
HELP_TEXT = ("q/Esc quit | space place | n/p style | u undo | c clear | f freeze | "
             "i invert mask | h landmarks | s save")


class App:
    """Per-frame pipeline. Tracker/segmenter are injected so tests can fake them."""

    def __init__(self, styles: list[Style], tracker, segmenter=None, size: tuple[int, int] = (1280, 720),
                 face_tracker=None):
        if not styles:
            raise ValueError("no styles available")
        self.styles = styles
        self.tracker = tracker
        self.segmenter = segmenter
        self.face_tracker = face_tracker
        self.W, self.H = size
        self.idx = 0
        self.stickers: list[Sticker] = []
        self.gesture = Gesture()
        self.show_landmarks = False
        self.flash_start = -math.inf
        self.flash_dur = 0.18
        self.toast: tuple[str, float] = ("", -math.inf)
        self.fps = 0.0
        self._last_t: Optional[float] = None
        self.last_state: Optional[GestureState] = None
        self.last_composed: Optional[np.ndarray] = None

    # ---- state helpers ------------------------------------------------------
    @property
    def style(self) -> Style:
        return self.styles[self.idx]

    def say(self, text: str, now: float, dur: float = 1.5) -> None:
        self.toast = (text, now + dur)

    def placement_rect(self, box: Rect, style: Optional[Style] = None) -> Optional[Rect]:
        r = clamp_rect(*box, self.W, self.H)
        if r is None:
            return None
        return fit_aspect(r, (style or self.style).aspect)

    def default_box(self) -> Rect:
        w, h = int(self.W * 0.45), int(self.H * 0.6)
        return ((self.W - w) // 2, (self.H - h) // 2, w, h)

    def place(self, box: Rect, now: float) -> bool:
        r = self.placement_rect(box)
        if r is None or r[2] < MIN_BOX_PX or r[3] < MIN_BOX_PX:
            self.say("box too small", now)
            return False
        style = self.style
        self.stickers.append(Sticker(style, r))
        if len(self.stickers) > MAX_STICKERS:
            self.stickers.pop(0)
        self.idx = (self.idx + 1) % len(self.styles)
        self.flash_start = now
        self.say(f"placed: {style.name}", now)
        return True

    # ---- per frame ------------------------------------------------------------
    def process(self, frame: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
        """frame: mirrored BGR camera frame (W x H). Returns (display, composed).

        `composed` = camera + covers + live box (what screenshots/recordings get);
        `display`  = composed + HUD (style name, help bar, toasts).
        """
        if self._last_t is not None:
            dt = max(now - self._last_t, 1e-6)
            self.fps = 1.0 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
        self._last_t = now
        ts_ms = int(now * 1000)

        # 1) detection on the RAW frame, before any overlay is drawn
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = self.tracker.detect(rgb, ts_ms) if self.tracker is not None else []
        mask = None
        if self.segmenter is not None and any(s.needs_mask for s in self.stickers):
            mask = self.segmenter.segment(rgb, ts_ms)
        faces = None
        if self.face_tracker is not None and any(s.needs_faces for s in self.stickers):
            faces = self.face_tracker.detect(rgb, ts_ms)

        # 2) gesture -> maybe place a cover
        state = self.gesture.update(hands, now)
        self.last_state = state
        if state.click and state.box is not None:
            self.place(state.box, now)

        # 3) render covers, oldest first (newest on top); covers are opaque, so skip
        #    any cover that sits entirely underneath a newer one
        out = frame.copy()
        for i, s in enumerate(self.stickers):
            x, y, w, h = s.rect
            if any(o.rect[0] <= x and o.rect[1] <= y and x + w <= o.rect[0] + o.rect[2]
                   and y + h <= o.rect[1] + o.rect[3] for o in self.stickers[i + 1:]):
                continue
            s.render(out, frame, mask, faces)

        # 4) live box + feedback
        self._draw_live(out, state)
        a = 1.0 - (now - self.flash_start) / self.flash_dur
        if 0.0 < a <= 1.0:
            cv2.addWeighted(out, 1.0 - 0.75 * a, np.full_like(out, 255), 0.75 * a, 0, dst=out)
        self.last_composed = out

        display = out.copy()
        self._draw_hud(display, now)
        return display, out

    def _draw_live(self, out: np.ndarray, st: GestureState) -> None:
        if self.show_landmarks:
            for lm in st.hands:
                for p in lm:
                    cv2.circle(out, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, (int(p[0]), int(p[1])), 3, (40, 40, 40), 1, cv2.LINE_AA)
        if st.hint:
            (tw, _), _ = cv2.getTextSize(st.hint, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            put_label(out, st.hint, ((self.W - tw) // 2 - 6, 60), scale=0.8, thickness=2,
                      color=(255, 255, 255), bg=(0, 0, 0))
        if st.box is None or st.corners is None:
            return
        rect = self.placement_rect(st.box)
        ok = st.box_valid and rect is not None and rect[2] >= MIN_BOX_PX and rect[3] >= MIN_BOX_PX
        col = GREEN if ok else ORANGE
        if rect is not None:
            x, y, w, h = rect
            if rect != clamp_rect(*st.box, self.W, self.H):      # aspect-fitted: show raw box faintly
                bx, by, bw, bh = st.box
                cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (40, 120, 40), 1, cv2.LINE_AA)
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 2, cv2.LINE_AA)
            label = f"next: {self.style.name}" if ok else "too small"
            ly = y - 30 if y >= 34 else y + 4
            put_label(out, label, (x, ly), scale=0.55, color=(255, 255, 255), bg=(0, 0, 0))
        for (cx, cy), pinched in zip(st.corners, st.pinching):
            c = (int(round(cx)), int(round(cy)))
            if pinched:
                cv2.circle(out, c, 11, YELLOW, -1, cv2.LINE_AA)
                cv2.circle(out, c, 11, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(out, c, 11, col, 2, cv2.LINE_AA)

    def _draw_hud(self, img: np.ndarray, now: float) -> None:
        put_label(img, f"[{self.idx + 1}/{len(self.styles)}] {self.style.name}", (10, 10),
                  scale=0.7, thickness=2)
        n_frozen = sum(s.frozen for s in self.stickers)
        extra = f"  frozen {n_frozen}" if n_frozen else ""
        mask_txt = "  mask INVERTED" if (self.segmenter is not None and self.segmenter.invert) else ""
        put_label(img, f"{self.fps:4.1f} fps  covers {len(self.stickers)}{extra}{mask_txt}", (10, 46),
                  scale=0.5)
        text, until = self.toast
        if text and now < until:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            put_label(img, text, ((self.W - tw) // 2 - 5, 100), scale=0.7, thickness=2)
        bar = 30
        roi = img[self.H - bar:self.H]
        roi[:] = (roi.astype(np.float32) * 0.4).astype(np.uint8)
        cv2.putText(img, HELP_TEXT, (10, self.H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (235, 235, 235), 1, cv2.LINE_AA)

    # ---- keys -------------------------------------------------------------------
    def handle_key(self, key: int, now: float) -> bool:
        """Returns False when the app should quit."""
        if key in (ord("q"), 27):
            return False
        if key == ord(" "):
            st = self.last_state
            box = st.box if (st is not None and st.box is not None) else self.default_box()
            self.place(box, now)
        elif key == ord("n"):
            self.idx = (self.idx + 1) % len(self.styles)
            self.say(f"style: {self.style.name}", now)
        elif key == ord("p"):
            self.idx = (self.idx - 1) % len(self.styles)
            self.say(f"style: {self.style.name}", now)
        elif key == ord("u"):
            if self.stickers:
                self.say(f"undo: {self.stickers.pop().style.name}", now)
        elif key == ord("c"):
            self.stickers.clear()
            self.say("cleared", now)
        elif key == ord("f"):
            if self.stickers:
                self.say("frozen" if self.stickers[-1].toggle_freeze() else "live again", now)
        elif key == ord("i"):
            if self.segmenter is not None:
                self.segmenter.invert = not self.segmenter.invert
                self.say(f"mask {'inverted' if self.segmenter.invert else 'normal'}", now)
            else:
                self.say("no cutout styles loaded", now)
        elif key == ord("h"):
            self.show_landmarks = not self.show_landmarks
        elif key == ord("s"):
            self.save_screenshot(now)
        return True

    def save_screenshot(self, now: float) -> Optional[Path]:
        if self.last_composed is None:
            return None
        SHOTS_DIR.mkdir(exist_ok=True)
        path = SHOTS_DIR / f"cover_{time.strftime('%Y%m%d_%H%M%S')}_{int(now * 1000) % 1000:03d}.png"
        cv2.imwrite(str(path), self.last_composed)
        self.say(f"saved {path.name}", now)
        log(f"screenshot -> {path}")
        return path


# =============================================================================
# main / CLI
# =============================================================================
def pick_slot(image_path: str) -> int:
    """Open an image, let the user drag the live area, print the normalised slot."""
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"could not read {image_path}", file=sys.stderr)
        return 1
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:            # show transparency over a checkerboard
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        checker = np.where(((yy // 16 + xx // 16) % 2)[..., None] == 0, 200, 150).astype(np.uint8)
        img = alpha_over_bgr(np.repeat(checker, 3, axis=2), img)
    h, w = img.shape[:2]
    scale = min(1.0, 900 / h, 1400 / w)
    disp = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    win = "pick slot: drag the live area, ENTER/SPACE = ok, c = cancel"
    x, y, rw, rh = cv2.selectROI(win, disp, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if rw == 0 or rh == 0:
        print("cancelled")
        return 1
    dh, dw = disp.shape[:2]
    slot = [round(x / dw, 4), round(y / dh, 4), round(rw / dw, 4), round(rh / dh, 4)]
    print(f'"slot": {json.dumps(slot)}')
    return 0


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


CAMERA_HELP = """
Could not read from the camera.
  * macOS: System Settings > Privacy & Security > Camera -> enable the app you launched
    this from (Terminal, iTerm, VS Code ...), then quit and reopen that app.
  * Try another index: --camera 1  (Continuity Camera / virtual cams often take 0)
  * Close other apps that are using the camera (Zoom, FaceTime, browser tabs).
"""


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=APP_NAME)
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--styles", type=Path, default=None,
                   help="path to covers.json (default: ./covers.json if present)")
    p.add_argument("--only-custom", action="store_true", help="use only styles from covers.json")
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the feed")
    p.add_argument("--record", type=Path, default=None, metavar="OUT.mp4", help="record the output video")
    p.add_argument("--pick-slot", metavar="IMAGE", default=None,
                   help="select the live area of a cover image and print its normalised slot")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.pick_slot:
        return pick_slot(args.pick_slot)

    styles_path = args.styles
    if styles_path is None and (ROOT / "covers.json").is_file():
        styles_path = ROOT / "covers.json"
    styles = load_styles(styles_path, args.only_custom)
    log(f"{len(styles)} styles: " + ", ".join(s.name for s in styles))

    try:
        tracker = HandTracker(ensure_model("hand_landmarker.task"))
    except Exception as e:  # noqa: BLE001
        print(f"[album] ERROR: hand tracker unavailable: {e}", file=sys.stderr)
        return 1
    segmenter = None
    if any(s.mode == "cutout" for s in styles):
        try:
            segmenter = Segmenter(ensure_model("selfie_segmenter.tflite"))
        except Exception as e:  # noqa: BLE001
            warn(f"segmenter unavailable, cutout covers will act like windows: {e}")
    face_tracker = None
    if any(s.face_layout for s in styles):
        try:
            face_tracker = FaceTracker(ensure_model("face_landmarker.task"))
        except Exception as e:  # noqa: BLE001
            warn(f"face tracker unavailable, face stickers disabled: {e}")

    W, H = args.width, args.height
    cap = open_camera(args.camera, W, H)
    if not cap.isOpened():
        print(CAMERA_HELP, file=sys.stderr)
        return 1

    writer = None
    if args.record:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 5 <= fps <= 120 else 30.0
        writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            warn(f"could not open {args.record} for writing; recording disabled")
            writer = None
        else:
            log(f"recording to {args.record} at {fps:.0f} fps")

    app = App(styles, tracker, segmenter, (W, H), face_tracker=face_tracker)
    win = APP_NAME
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, W, H)
    log("show both hands, pinch thumb+index on both to place a cover. q to quit.")

    fails = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    print(CAMERA_HELP, file=sys.stderr)
                    return 1
                cv2.waitKey(10)
                continue
            fails = 0
            frame = fit_frame(frame, W, H)
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            display, composed = app.process(frame, now)
            if writer is not None:
                writer.write(composed)
            cv2.imshow(win, display)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not app.handle_key(key, now):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            log(f"saved recording {args.record}")
        tracker.close()
        if segmenter is not None:
            segmenter.close()
        if face_tracker is not None:
            face_tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
