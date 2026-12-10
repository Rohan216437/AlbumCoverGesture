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
  Style ............ data-driven cover style + parsing/loading (built-ins + covers.json)
  effects .......... pixelate / grain / bw / duotone / blur / posterize
  Sticker .......... one placed cover: cached static layers + live per-frame content
  HandTracker ...... MediaPipe Tasks HandLandmarker (VIDEO mode)
  Segmenter ........ MediaPipe Tasks ImageSegmenter (confidence masks)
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
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

APP_NAME = "Album Cover Hand Filter"
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SHOTS_DIR = ROOT / "screenshots"

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                               "selfie_segmenter/float16/latest/selfie_segmenter.tflite",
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
# Style
# =============================================================================
KNOWN_EFFECTS = ("pixelate", "grain", "bw", "duotone", "blur", "posterize")
KNOWN_DECOR = ("barcode", "label", "sparkles")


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
    texture: float = 0.0                         # static grain baked into the background
    title: Optional[str] = None
    title_color: BGR = (255, 255, 255)
    title_pos: tuple = (0.5, 0.1)
    title_size: float = 0.08                     # fraction of cover height
    title_font: int = cv2.FONT_HERSHEY_DUPLEX
    overlay: Optional[np.ndarray] = None         # BGRA, drawn on top of everything
    aspect: Optional[float] = None               # w/h, fitted inside the hand box
    decor: list = field(default_factory=list)    # extra vector bits (barcode/label/sparkles)
    source: str = "built-in"

    def __post_init__(self) -> None:
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
        c0, c1 = (np.array(c, np.float32) for c in self.duotone)
        self.duo_lut = np.clip(c0 * (1 - t) + c1 * t + 0.5, 0, 255).astype(np.uint8)   # (256, 3)
        n = max(2, int(self.levels))
        step = 255.0 / (n - 1)
        self.post_lut = np.round(np.round(np.arange(256) / step) * step).clip(0, 255).astype(np.uint8)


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


def _parse_decor(items, where: str) -> list:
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
        if "texture" in d:
            kw["texture"] = max(0.0, float(d["texture"]))

        if d.get("title"):
            kw["title"] = str(d["title"])
        if "title_color" in d:
            kw["title_color"] = hex_to_bgr(d["title_color"])
        if "title_pos" in d:
            kw["title_pos"] = _floats(d["title_pos"], 2, f"{where} title_pos")
        if "title_size" in d:
            kw["title_size"] = max(0.0, float(d["title_size"]))
        if "title_font" in d:
            f = str(d["title_font"]).lower()
            if f not in FONTS:
                warn(f"{where}: unknown title_font {f!r} (known: {', '.join(FONTS)})")
            kw["title_font"] = FONTS.get(f, cv2.FONT_HERSHEY_DUPLEX)

        if d.get("aspect") is not None:
            a = float(d["aspect"])
            kw["aspect"] = a if a > 0 else None
        kw["decor"] = _parse_decor(d.get("decor"), where)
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
    return builtins + custom


# =============================================================================
# effects
# =============================================================================
def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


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
# Sticker  (one placed cover)
# =============================================================================
def _draw_decor(top: np.ndarray, d: dict, w: int, h: int) -> None:
    kind = d["type"]
    if kind == "barcode":
        cx, cy = d.get("pos", [0.5, 0.9])
        bw, bh = d.get("size", [0.16, 0.07])
        pw, ph = max(8, int(bw * w)), max(6, int(bh * h))
        x0, y0 = int(cx * w - pw / 2), int(cy * h - ph / 2)
        cv2.rectangle(top, (x0, y0), (x0 + pw, y0 + ph), (255, 255, 255, 255), -1)
        rng = np.random.default_rng(d.get("seed", 42))
        x = x0 + max(2, pw // 14)
        end = x0 + pw - max(2, pw // 14)
        bar_h = int(ph * 0.78)
        unit = max(1, pw // 70)
        while x < end:
            bwid = unit * int(rng.integers(1, 4))
            if rng.random() < 0.62:
                cv2.rectangle(top, (x, y0 + 2), (min(x + bwid - 1, end), y0 + 2 + bar_h),
                              (0, 0, 0, 255), -1)
            x += bwid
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
        cv2.rectangle(top, (x0, y0), (x0 + tw + 2 * pad, y0 + th + 2 * pad), (*bg, 255), -1)
        cv2.putText(top, text, (x0 + pad, y0 + pad + th), font, scale, (*col, 255), thick, cv2.LINE_AA)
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
                cv2.fillPoly(top, [pts], col, cv2.LINE_AA)
            else:                    # dot
                cv2.circle(top, (px, py), max(2, int(r * 0.45)), col, -1, cv2.LINE_AA)


def build_base(style: Style, w: int, h: int) -> np.ndarray:
    """Static background of a cover (colour/gradient + image + texture), BGR uint8."""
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
        _draw_decor(top, d, w, h)
    if style.title:
        cx, cy = style.title_pos
        draw_text_fit(top, style.title, (cx * w, cy * h), style.title_size * h, 0.9 * w,
                      (*style.title_color, 255), style.title_font)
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
    def needs_mask(self) -> bool:
        return self.style.mode == "cutout" and not (self.frozen and self.frozen_patch is not None)

    def toggle_freeze(self) -> bool:
        self.frozen = not self.frozen
        self.frozen_patch = self.last_patch.copy() if (self.frozen and self.last_patch is not None) else None
        return self.frozen

    def compose(self, cam: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
        """Build this frame's cover patch from the raw camera frame (+ person mask)."""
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
        if self.top_bbox is not None:
            bx, by, bw, bh = self.top_bbox
            region = patch[by:by + bh, bx:bx + bw].astype(np.float32)
            patch[by:by + bh, bx:bx + bw] = np.clip(self.top_rgb + region * self.top_inv_a + 0.5,
                                                    0, 255).astype(np.uint8)
        return patch

    def render(self, out: np.ndarray, cam: np.ndarray, mask: Optional[np.ndarray]) -> None:
        x, y, w, h = self.rect
        if self.frozen and self.frozen_patch is not None:
            out[y:y + h, x:x + w] = self.frozen_patch
            return
        patch = self.compose(cam, mask)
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

    def __init__(self, styles: list[Style], tracker, segmenter=None, size: tuple[int, int] = (1280, 720)):
        if not styles:
            raise ValueError("no styles available")
        self.styles = styles
        self.tracker = tracker
        self.segmenter = segmenter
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
            s.render(out, frame, mask)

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

    app = App(styles, tracker, segmenter, (W, H))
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
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
