"""Headless tests: rendering, effects, style loading and the gesture state machine.

No webcam needed.  Run:   python test_album_filter.py
(set ALBUM_SKIP_MODELS=1 to skip the one test that loads the real MediaPipe models)
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import album_filter as af

W, H = 1280, 720


# ----------------------------------------------------------------------------- fakes
def synthetic_frame(seed: int = 0) -> np.ndarray:
    """A colourful, position-dependent test frame (so 'same screen position' is checkable)."""
    yy, xx = np.mgrid[0:H, 0:W]
    f = np.stack([(xx * 255 // W), (yy * 255 // H), ((xx + yy + seed * 37) % 256)], axis=2).astype(np.uint8)
    cv2.circle(f, (W // 2, H // 2), 120, (40, 200, 240), -1)
    return f


def fake_hand(cx: float, cy: float, pinch_ratio: float, scale: float = 100.0) -> np.ndarray:
    """21 landmarks (pixels) whose thumb/index midpoint is (cx, cy) and whose
    dist(4,8)/dist(0,9) equals pinch_ratio."""
    lm = np.zeros((21, 2), np.float32)
    lm[:] = (cx, cy + scale)                 # park everything near the wrist
    lm[0] = (cx, cy + scale)                 # wrist
    lm[9] = (cx, cy)                         # middle MCP  -> dist(0,9) = scale
    gap = pinch_ratio * scale
    lm[4] = (cx - gap / 2, cy)               # thumb tip
    lm[8] = (cx + gap / 2, cy)               # index tip
    return lm


class FakeTracker:
    def __init__(self):
        self.hands: list[np.ndarray] = []
        self.timestamps: list[int] = []

    def detect(self, rgb, ts_ms):
        self.timestamps.append(ts_ms)
        return [h.copy() for h in self.hands]


class FakeSegmenter:
    """Person = left half of the frame."""

    def __init__(self):
        self.invert = False
        self.calls = 0

    def segment(self, rgb, ts_ms):
        self.calls += 1
        m = np.zeros(rgb.shape[:2], np.float32)
        m[:, : rgb.shape[1] // 2] = 1.0
        return 1.0 - m if self.invert else m


def fake_face(cx: float = 640, cy: float = 330, width: float = 200, mirrored: bool = False) -> np.ndarray:
    """478 face-mesh points: all at the face centre, except the ones the sticker code reads."""
    lm = np.zeros((478, 2), np.float32)
    lm[:] = (cx, cy)
    rng = np.random.default_rng(0)
    for ids in af.FACE_REGIONS.values():          # scatter region points over the upper face
        for i in ids:
            lm[i] = (cx + rng.uniform(-0.35, 0.35) * width, cy + rng.uniform(-0.45, 0.1) * width)
    left, right = (cx - width / 2, cy), (cx + width / 2, cy)
    lm[af.LM_FACE_LEFT], lm[af.LM_FACE_RIGHT] = (right, left) if mirrored else (left, right)
    ea, eb = (cx - width * 0.3, cy - 20), (cx + width * 0.3, cy - 20)
    lm[af.LM_EYE_A], lm[af.LM_EYE_B] = (eb, ea) if mirrored else (ea, eb)
    lm[af.LM_LIP_BOTTOM] = (cx, cy + width * 0.45)
    return lm


class FakeFaceTracker:
    def __init__(self):
        self.calls = 0

    def detect(self, rgb, ts_ms):
        self.calls += 1
        return [fake_face()]


def style(**kw) -> af.Style:
    s = af.parse_style({"name": "t", **kw}, None)
    assert s is not None, kw
    return s


# ----------------------------------------------------------------------------- tests
class TestUtils(unittest.TestCase):
    def test_hex(self):
        self.assertEqual(af.hex_to_bgr("#FF8000"), (0, 128, 255))
        self.assertEqual(af.hex_to_bgr("0f0"), (0, 255, 0))
        with self.assertRaises(ValueError):
            af.hex_to_bgr("#12")

    def test_clamp_rect(self):
        self.assertEqual(af.clamp_rect(-50, -10, 200, 100, W, H), (0, 0, 150, 90))
        self.assertEqual(af.clamp_rect(1200, 700, 500, 500, W, H), (1200, 700, 80, 20))
        self.assertIsNone(af.clamp_rect(2000, 0, 10, 10, W, H))

    def test_fit_aspect(self):
        self.assertEqual(af.fit_aspect((0, 0, 400, 200), 1.0), (100, 0, 200, 200))
        self.assertEqual(af.fit_aspect((0, 0, 200, 400), 1.0), (0, 100, 200, 200))
        self.assertEqual(af.fit_aspect((5, 5, 300, 100), None), (5, 5, 300, 100))

    def test_slot_to_px(self):
        self.assertEqual(af.slot_to_px((0, 0, 1, 1), 300, 200), (0, 0, 300, 200))
        self.assertEqual(af.slot_to_px((0.25, 0.5, 0.5, 0.25), 400, 400), (100, 200, 200, 100))
        x, y, w, h = af.slot_to_px((0.99, 0.99, 0.5, 0.5), 100, 100)
        self.assertTrue(x + w <= 100 and y + h <= 100 and w >= 1 and h >= 1)

    def test_fit_frame_crops_not_stretches(self):
        f = np.zeros((480, 640, 3), np.uint8)   # 4:3 -> 16:9
        self.assertEqual(af.fit_frame(f, W, H).shape, (H, W, 3))


class TestEffects(unittest.TestCase):
    def setUp(self):
        self.img = synthetic_frame()[100:400, 200:600].copy()

    def test_every_effect_keeps_shape_and_dtype(self):
        for eff in af.KNOWN_EFFECTS:
            out = af.apply_effects(self.img, style(effect=eff))
            self.assertEqual(out.shape, self.img.shape, eff)
            self.assertEqual(out.dtype, np.uint8, eff)

    def test_chain_and_no_aliasing(self):
        s = style(effect=["pixelate", "duotone", "grain", "blur", "posterize", "bw"])
        before = self.img.copy()
        out = af.apply_effects(self.img, s)
        self.assertTrue(np.array_equal(before, self.img), "input must not be modified")
        self.assertEqual(out.shape, self.img.shape)
        out2 = af.apply_effects(self.img, style())    # no effects -> copy, not a view
        out2[:] = 0
        self.assertTrue(np.array_equal(before, self.img))

    def test_pixelate_makes_blocks(self):
        out = af.apply_effects(self.img, style(effect="pixelate", pixel_blocks=4))
        self.assertLessEqual(len(np.unique(out.reshape(-1, 3), axis=0)), 4 * 3 + 4)

    def test_bw_is_gray(self):
        out = af.apply_effects(self.img, style(effect="bw"))
        self.assertTrue(np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2]))

    def test_duotone_uses_the_two_colours(self):
        black = np.zeros((10, 10, 3), np.uint8)
        white = np.full((10, 10, 3), 255, np.uint8)
        s = style(effect="duotone", duotone=["#102030", "#F0E0D0"])
        self.assertEqual(tuple(af.apply_effects(black, s)[0, 0]), af.hex_to_bgr("#102030"))
        self.assertEqual(tuple(af.apply_effects(white, s)[0, 0]), af.hex_to_bgr("#F0E0D0"))

    def test_posterize_levels(self):
        out = af.apply_effects(self.img, style(effect="posterize", levels=3))
        self.assertTrue(set(np.unique(out)) <= {0, 128, 255})

    def test_grain_changes_pixels(self):
        out = af.apply_effects(self.img, style(effect="grain", grain=20))
        self.assertGreater(np.abs(out.astype(int) - self.img.astype(int)).mean(), 3)

    def test_tiny_region(self):
        tiny = self.img[:1, :1].copy()
        for eff in af.KNOWN_EFFECTS:
            self.assertEqual(af.apply_effects(tiny, style(effect=eff)).shape, tiny.shape)


class TestStyleLoading(unittest.TestCase):
    def test_builtins_parse(self):
        styles = af.load_styles(None)
        self.assertEqual(len(styles), len(af.BUILTIN_STYLES))
        self.assertTrue(any(s.mode == "cutout" for s in styles))

    def test_defaults_and_gradient(self):
        s = style(background=["#000000", "#FFFFFF"])
        self.assertEqual(s.mode, "window")
        self.assertEqual(s.slot, (0.0, 0.0, 1.0, 1.0))
        base = af.build_base(s, 50, 100)
        self.assertLess(base[0, 0, 0], 10)
        self.assertGreater(base[-1, 0, 0], 245)

    def test_bad_values_are_skipped_not_crashing(self):
        self.assertIsNone(af.parse_style({"name": "x", "background": "nope"}, None))
        self.assertIsNone(af.parse_style({"name": "x", "slot": [0, 0, 1]}, None))
        s = af.parse_style({"name": "x", "effect": ["sparkle", "bw"], "mode": "weird"}, None)
        self.assertEqual(s.effects, ["bw"])
        self.assertEqual(s.mode, "window")

    def test_json_relative_paths_missing_files_and_alpha(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "art").mkdir()
            rgba = np.zeros((40, 40, 4), np.uint8)
            rgba[:20, :, :] = (0, 0, 255, 255)           # top half opaque red, bottom transparent
            cv2.imwrite(str(d / "art" / "half.png"), rgba)
            cfg = {"styles": [
                {"name": "ok", "image": "art/half.png", "background": "#00FF00"},
                {"name": "missing", "image": "art/nope.png"},
                {"name": "missing overlay", "overlay": "art/nope.png"},
                "not a dict",
            ]}
            (d / "covers.json").write_text(json.dumps(cfg))
            custom = af.load_styles(d / "covers.json", only_custom=True)
            self.assertEqual([s.name for s in custom], ["ok"])
            base = af.build_base(custom[0], 40, 40)
            self.assertEqual(tuple(base[5, 5]), (0, 0, 255))     # image
            self.assertEqual(tuple(base[35, 5]), (0, 255, 0))    # background shows through alpha
            allstyles = af.load_styles(d / "covers.json")
            self.assertEqual(len(allstyles), len(af.BUILTIN_STYLES) + 1)

    def test_only_custom_falls_back(self):
        self.assertEqual(len(af.load_styles(Path("/nonexistent/covers.json"), only_custom=True)),
                         len(af.BUILTIN_STYLES))

    def test_shipped_covers_json(self):
        path = af.ROOT / "covers.json"
        if not path.exists():
            self.skipTest("no covers.json")
        custom = af.load_styles(path, only_custom=True)
        self.assertEqual({s.mode for s in custom}, {"window", "cutout"})


class TestSticker(unittest.TestCase):
    def setUp(self):
        self.cam = synthetic_frame()

    def test_window_shows_camera_at_same_screen_position(self):
        s = style(background="#FF0000", slot=[0.25, 0.25, 0.5, 0.5])
        st = af.Sticker(s, (100, 50, 400, 300))
        out = np.zeros_like(self.cam)
        st.render(out, self.cam, None)
        sx, sy, sw, sh = st.slot_px
        x, y = 100 + sx, 50 + sy
        self.assertTrue(np.array_equal(out[y:y + sh, x:x + sw], self.cam[y:y + sh, x:x + sw]))
        self.assertEqual(tuple(out[55, 105]), (0, 0, 255))    # background outside the slot
        self.assertEqual(out[0, 0].sum(), 0)                  # untouched outside the cover

    def test_base_is_cached_and_content_is_live(self):
        st = af.Sticker(style(slot=[0.1, 0.1, 0.8, 0.8]), (0, 0, 300, 300))
        base_id = id(st.base)
        out1, out2 = np.zeros_like(self.cam), np.zeros_like(self.cam)
        st.render(out1, self.cam, None)
        st.render(out2, 255 - self.cam, None)
        self.assertEqual(id(st.base), base_id)
        self.assertFalse(np.array_equal(out1[:300, :300], out2[:300, :300]))

    def test_cutout_uses_mask(self):
        s = style(mode="cutout", background="#0000FF")
        st = af.Sticker(s, (W // 2 - 200, 100, 400, 300))     # straddles the mask edge
        mask = FakeSegmenter().segment(self.cam, 0)
        out = np.zeros_like(self.cam)
        st.render(out, self.cam, mask)
        self.assertTrue(np.array_equal(out[200, W // 2 - 150], self.cam[200, W // 2 - 150]))  # person
        self.assertEqual(tuple(out[200, W // 2 + 150]), (255, 0, 0))                          # background

    def test_title_border_overlay_are_drawn_on_top(self):
        ov = np.zeros((10, 10, 4), np.uint8)
        ov[:, :5] = (0, 255, 0, 255)                       # left half opaque green
        s = style(title="hello", title_color="#000000", slot_border="#FFFFFF",
                  slot=[0.2, 0.2, 0.6, 0.6], slot_border_width=0.03)
        s.overlay = ov
        st = af.Sticker(s, (0, 0, 400, 400))
        self.assertIsNotNone(st.top_bbox)
        out = np.zeros_like(self.cam)
        st.render(out, self.cam, None)
        self.assertEqual(tuple(out[200, 50]), (0, 255, 0))    # overlay wins
        self.assertEqual(tuple(out[200, 325]), (255, 255, 255))  # border just right of the slot (slot ends at x=320)

    def test_builtin_and_example_styles_render(self):
        mask = FakeSegmenter().segment(self.cam, 0)
        styles = af.load_styles(af.ROOT / "covers.json")
        if (af.ROOT / "covers.example.json").exists():
            styles += af.load_styles(af.ROOT / "covers.example.json", only_custom=True)
        for s in styles:
            for rect in [(0, 0, 61, 61), (300, 100, 500, 400), (W - 200, H - 150, 200, 150)]:
                out = self.cam.copy()
                af.Sticker(s, rect).render(out, self.cam, mask, [fake_face()])

    def test_freeze(self):
        st = af.Sticker(style(), (0, 0, 200, 200))
        out = np.zeros_like(self.cam)
        st.render(out, self.cam, None)
        st.toggle_freeze()
        out2 = np.zeros_like(self.cam)
        st.render(out2, 255 - self.cam, None)
        self.assertTrue(np.array_equal(out[:200, :200], out2[:200, :200]))
        st.toggle_freeze()
        st.render(out2, 255 - self.cam, None)
        self.assertFalse(np.array_equal(out[:200, :200], out2[:200, :200]))


class TestGesture(unittest.TestCase):
    L, R = (300, 200), (900, 500)

    def frame(self, g, t, pl, pr, swap=False):
        hands = [fake_hand(*self.L, pl), fake_hand(*self.R, pr)]
        if swap:
            hands.reverse()
        return g.update(hands, t)

    def test_sorting_and_box(self):
        g = af.Gesture()
        st = self.frame(g, 0.0, 0.8, 0.8, swap=True)
        self.assertLess(st.corners[0][0], st.corners[1][0])
        self.assertEqual(st.box, (300, 200, 600, 300))
        self.assertTrue(st.box_valid)

    def test_click_needs_three_frames_of_both_pinching(self):
        g = af.Gesture()
        clicks = [self.frame(g, i / 30, 0.1, 0.1).click for i in range(10)]
        self.assertEqual(clicks, [False, False, True] + [False] * 7)

    def test_one_hand_pinching_never_clicks(self):
        g = af.Gesture()
        self.assertFalse(any(self.frame(g, i / 30, 0.1, 0.9).click for i in range(20)))

    def test_no_refire_until_release_then_cooldown(self):
        g = af.Gesture()
        t = 0.0
        fired = []
        for _ in range(3):
            fired.append(self.frame(g, t, 0.1, 0.1).click); t += 0.033
        self.assertEqual(fired, [False, False, True])
        for _ in range(60):                       # hold for 2 s: no re-fire
            self.assertFalse(self.frame(g, t, 0.1, 0.1).click); t += 0.033
        self.frame(g, t, 0.9, 0.9); t += 0.033    # release
        g2 = af.Gesture()                         # cooldown check on a fresh machine
        for i in range(3):
            g2.update([fake_hand(*self.L, 0.1), fake_hand(*self.R, 0.1)], i * 0.03)
        g2.update([fake_hand(*self.L, 0.9), fake_hand(*self.R, 0.9)], 0.1)   # release
        re = [g2.update([fake_hand(*self.L, 0.1), fake_hand(*self.R, 0.1)], 0.2 + i * 0.03).click
              for i in range(5)]
        self.assertFalse(any(re), "inside the 1 s cooldown")
        g2.update([fake_hand(*self.L, 0.9), fake_hand(*self.R, 0.9)], 1.2)
        re = [g2.update([fake_hand(*self.L, 0.1), fake_hand(*self.R, 0.1)], 1.3 + i * 0.03).click
              for i in range(3)]
        self.assertEqual(re, [False, False, True])

    def test_hysteresis(self):
        g = af.Gesture()
        self.assertEqual(self.frame(g, 0, 0.35, 0.35).pinching, (False, False))  # not < 0.30
        self.assertEqual(self.frame(g, 0, 0.25, 0.25).pinching, (True, True))
        self.assertEqual(self.frame(g, 0, 0.40, 0.40).pinching, (True, True))    # not > 0.45
        self.assertEqual(self.frame(g, 0, 0.50, 0.30).pinching, (False, True))

    def test_small_box_never_clicks(self):
        g = af.Gesture()
        res = [g.update([fake_hand(500, 300, 0.1), fake_hand(540, 330, 0.1)], i / 30) for i in range(6)]
        self.assertFalse(res[-1].box_valid)
        self.assertFalse(any(r.click for r in res))

    def test_one_or_zero_hands(self):
        g = af.Gesture()
        self.assertEqual(g.update([fake_hand(300, 300, 0.1)], 0).hint, "show both hands")
        st = g.update([], 0)
        self.assertIsNone(st.box)
        self.assertIsNone(st.hint)

    def test_ema_smoothing(self):
        g = af.Gesture()
        g.update([fake_hand(100, 100, 0.8), fake_hand(900, 500, 0.8)], 0)
        st = g.update([fake_hand(200, 100, 0.8), fake_hand(900, 500, 0.8)], 0.03)
        self.assertAlmostEqual(st.corners[0][0], 150.0, places=3)

    def test_losing_a_hand_resets_streak(self):
        g = af.Gesture()
        self.frame(g, 0.00, 0.1, 0.1)
        self.frame(g, 0.03, 0.1, 0.1)
        g.update([fake_hand(*self.L, 0.1)], 0.06)
        self.assertFalse(self.frame(g, 0.09, 0.1, 0.1).click)
        self.assertFalse(self.frame(g, 0.12, 0.1, 0.1).click)
        self.assertTrue(self.frame(g, 0.15, 0.1, 0.1).click)


class TestApp(unittest.TestCase):
    """Full per-frame pipeline with a scripted fake tracker."""

    def make(self):
        tr, seg = FakeTracker(), FakeSegmenter()
        app = af.App(af.load_styles(None), tr, seg, (W, H))
        return app, tr, seg

    def test_pinch_places_cycles_and_stacks(self):
        app, tr, seg = self.make()
        cam = synthetic_frame()
        t = 0.0
        n_styles = len(app.styles)
        for k in range(n_styles + 1):
            off = 20 * k
            tr.hands = [fake_hand(200 + off, 150, 0.8), fake_hand(900 + off, 600, 0.8)]
            for _ in range(3):
                app.process(cam, t); t += 0.04
            tr.hands = [fake_hand(200 + off, 150, 0.1), fake_hand(900 + off, 600, 0.1)]
            for _ in range(4):
                app.process(cam, t); t += 0.04
            t += 1.0
        self.assertEqual(len(app.stickers), n_styles + 1)
        self.assertEqual([s.style.name for s in app.stickers][:n_styles], [s.name for s in app.styles])
        self.assertIs(app.stickers[-1].style, app.styles[0])     # wrapped around
        self.assertEqual(app.idx, 1)
        self.assertGreater(seg.calls, 0, "cutout covers should request a mask")
        ts = tr.timestamps
        self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])))

    def test_display_and_composed(self):
        app, tr, _ = self.make()
        cam = synthetic_frame()
        tr.hands = [fake_hand(200, 150, 0.8), fake_hand(900, 600, 0.8)]
        display, composed = app.process(cam, 0.0)
        self.assertEqual(display.shape, cam.shape)
        self.assertFalse(np.array_equal(composed, cam))          # live box drawn
        self.assertFalse(np.array_equal(display, composed))      # HUD only on display
        self.assertTrue(np.array_equal(cam, synthetic_frame()))  # raw frame untouched

    def test_aspect_style_fits_inside_box(self):
        app, tr, _ = self.make()
        app.idx = next(i for i, s in enumerate(app.styles) if s.aspect == 1.0)
        self.assertTrue(app.place((100, 100, 600, 300), 0.0))
        x, y, w, h = app.stickers[-1].rect
        self.assertEqual(w, h)
        self.assertTrue(100 <= x and x + w <= 700 and 100 <= y and y + h <= 400)

    def test_fully_hidden_cover_is_skipped(self):
        app, _, _ = self.make()
        app.idx = 0
        app.place((400, 200, 200, 200), 0.0)
        app.place((300, 100, 500, 400), 0.0)
        app.process(synthetic_frame(), 0.1)
        self.assertIsNone(app.stickers[0].last_patch)     # hidden: never composed
        self.assertIsNotNone(app.stickers[1].last_patch)

    def test_box_off_screen_is_clamped(self):
        app, _, _ = self.make()
        app.idx = 0
        self.assertTrue(app.place((-300, -200, 800, 600), 0.0))
        x, y, w, h = app.stickers[-1].rect
        self.assertTrue(x >= 0 and y >= 0 and x + w <= W and y + h <= H)
        app.process(synthetic_frame(), 0.1)
        self.assertFalse(app.place((W - 30, H - 30, 500, 500), 0.2))   # too small after clamping

    def test_keys(self):
        app, _, seg = self.make()
        cam = synthetic_frame()
        app.process(cam, 0.0)
        self.assertTrue(app.handle_key(ord(" "), 0.1))           # manual place, default box
        self.assertEqual(len(app.stickers), 1)
        app.handle_key(ord("n"), 0.2); app.handle_key(ord("p"), 0.2)
        self.assertEqual(app.idx, 1)
        app.handle_key(ord("f"), 0.3)
        self.assertTrue(app.stickers[-1].frozen)
        app.handle_key(ord("i"), 0.3)
        self.assertTrue(seg.invert)
        app.handle_key(ord("h"), 0.3)
        self.assertTrue(app.show_landmarks)
        app.handle_key(ord("u"), 0.4)
        self.assertEqual(app.stickers, [])
        app.handle_key(ord(" "), 0.5); app.handle_key(ord("c"), 0.5)
        self.assertEqual(app.stickers, [])
        self.assertFalse(app.handle_key(ord("q"), 0.6))
        self.assertFalse(app.handle_key(27, 0.6))

    def test_screenshot(self):
        app, _, _ = self.make()
        app.process(synthetic_frame(), 0.0)
        with tempfile.TemporaryDirectory() as d:
            old = af.SHOTS_DIR
            af.SHOTS_DIR = Path(d)
            try:
                p = app.save_screenshot(0.0)
            finally:
                af.SHOTS_DIR = old
            self.assertIsNotNone(cv2.imread(str(p)))


class TestNewEffects(unittest.TestCase):
    def setUp(self):
        self.img = synthetic_frame()[100:400, 200:600].copy()

    def test_tint(self):
        black = np.zeros((4, 4, 3), np.uint8)
        out = af.apply_effects(black, style(effect="tint", tint="#FF0000", tint_strength=0.5))
        self.assertEqual(tuple(out[0, 0]), (0, 0, 128))

    def test_contrast_brightness(self):
        mid = np.full((4, 4, 3), 100, np.uint8)
        out = af.apply_effects(mid, style(effect="contrast", contrast=2.0, brightness=10))
        self.assertEqual(int(out[0, 0, 0]), (100 - 128) * 2 + 128 + 10)

    def test_saturation_zero_is_gray(self):
        out = af.apply_effects(self.img, style(effect="saturation", saturation=0.0))
        self.assertLessEqual(int(np.abs(out[..., 0].astype(int) - out[..., 2].astype(int)).max()), 2)

    def test_vignette_darkens_corners_only(self):
        white = np.full((100, 100, 3), 200, np.uint8)
        out = af.apply_effects(white, style(effect="vignette", vignette=0.8))
        self.assertGreater(int(out[50, 50, 0]), 195)
        self.assertLess(int(out[0, 0, 0]), 80)

    def test_sketch_is_mostly_white_paper(self):
        out = af.apply_effects(self.img, style(effect=["sketch"]))
        self.assertEqual(out.shape, self.img.shape)
        self.assertGreater(float(out.mean()), 180)


class TestTextAndDecor(unittest.TestCase):
    def font(self, name):
        p = af.resolve_font(name)
        if p is None or af.PILImage is None:
            self.skipTest(f"font {name} / Pillow not available")
        return p

    def test_render_text_size_and_width(self):
        p = self.font("Times New Roman.ttf")
        img = af.render_text("DAMN.", p, None, (0, 0, 255), ink_w=500)
        self.assertEqual(img.shape[2], 4)
        self.assertLessEqual(abs(img.shape[1] - 500), 3)
        img = af.render_text("DAMN.", p, None, (0, 0, 255), ink_h=80)
        self.assertLessEqual(abs(img.shape[0] - 80), 3)

    def test_devanagari_and_ttc_face(self):
        p = self.font("Kohinoor.ttc")
        self.assertEqual(af._face_index(str(p), "Bold"), 3) if "Kohinoor" in p.name else None
        img = af.render_text("बैरण", p, "Bold", (30, 20, 210), ink_h=60, shadow=(100, 100, 160))
        self.assertIsNotNone(img)
        self.assertGreater(int((img[..., 3] > 128).sum()), 500)

    def test_missing_font_falls_back(self):
        s = af.parse_style({"name": "x", "title": "hi", "title_font": "NoSuchFont-123.ttf"}, None)
        self.assertIsNone(s.title_font_file)
        top = af.build_top(s, 300, 300, (0, 0, 300, 300))
        self.assertGreater(int(top[..., 3].sum()), 0)          # Hershey text still drawn

    def test_advisory_label(self):
        canvas = np.zeros((300, 300, 4), np.uint8)
        af._draw_decor(canvas, {"type": "advisory", "pos": [0.5, 0.5], "size": 0.5}, 300, 300)
        block = canvas[110:190, 80:220]
        self.assertTrue((block[..., 3] == 255).mean() > 0.95)    # opaque
        self.assertTrue((block[..., :3] == 255).all(axis=2).mean() > 0.2)   # white band
        self.assertTrue((block[..., :3] == 0).all(axis=2).mean() > 0.2)     # black parts

    def test_base_layer_decor_is_under_the_live_slot(self):
        s = style(background="#FFFFFF", slot=[0.25, 0.25, 0.5, 0.5],
                  decor=[{"type": "scribbles", "opacity": 1.0, "color": "#000000", "rows": 30}])
        self.assertEqual(s.decor[0]["layer"], "base")
        st = af.Sticker(s, (0, 0, 400, 400))
        self.assertLess(float(st.base.mean()), 254)             # scribbles on the paper
        cam = np.full((H, W, 3), 77, np.uint8)
        out = np.zeros_like(cam)
        st.render(out, cam, None)
        self.assertTrue((out[100:300, 100:300] == 77).all())   # live slot is clean


class TestFaceStickers(unittest.TestCase):
    def test_layout_is_deterministic(self):
        a = af.make_face_layout({"seed": 3, "count": 10})
        self.assertEqual(a, af.make_face_layout({"seed": 3, "count": 10}))
        self.assertEqual(len(a), 10)

    def test_stickers_follow_the_face(self):
        s = style(face_stickers={"count": 20, "lip_text": "SOUR"})
        self.assertIsNotNone(s.face_text_sprite)
        cam = np.full((H, W, 3), 90, np.uint8)
        st = af.Sticker(s, (300, 50, 700, 600))
        plain, one, moved = (np.zeros_like(cam) for _ in range(3))
        st.render(plain, cam, None, [])
        st.render(one, cam, None, [fake_face(640, 330)])
        st.render(moved, cam, None, [fake_face(500, 330)])
        self.assertTrue((plain[50:650, 300:1000] == 90).all())
        diff1 = np.abs(one.astype(int) - plain.astype(int)).sum(2) > 0
        diff2 = np.abs(moved.astype(int) - plain.astype(int)).sum(2) > 0
        self.assertGreater(int(diff1.sum()), 2000)
        ys, xs = np.nonzero(diff1)
        self.assertLess(abs(xs.mean() - 640), 80)               # centred on the face
        self.assertLess(np.nonzero(diff2)[1].mean(), xs.mean() - 80)   # moved with it

    def test_mirrored_landmarks_keep_stickers_upright(self):
        s = style(face_stickers={"count": 1, "seed": 1})
        cam = np.full((H, W, 3), 90, np.uint8)
        a, b = np.zeros_like(cam), np.zeros_like(cam)
        af.Sticker(s, (0, 0, W, H)).render(a, cam, None, [fake_face()])
        af.Sticker(s, (0, 0, W, H)).render(b, cam, None, [fake_face(mirrored=True)])
        self.assertTrue(np.array_equal(a, b))

    def test_app_runs_face_tracker_only_when_needed(self):
        ft = FakeFaceTracker()
        styles = af.load_styles(None) + [style(name="faces", face_stickers=True)]
        app = af.App(styles, FakeTracker(), FakeSegmenter(), (W, H), face_tracker=ft)
        cam = synthetic_frame()
        app.process(cam, 0.0)
        self.assertEqual(ft.calls, 0)
        app.idx = len(styles) - 1
        app.place(app.default_box(), 0.1)
        app.process(cam, 0.2)
        self.assertEqual(ft.calls, 1)
        app.handle_key(ord("f"), 0.3)        # frozen -> no more face tracking
        app.process(cam, 0.4)
        app.process(cam, 0.5)
        self.assertEqual(ft.calls, 1)        # frozen patch captured from the last frame


class TestShippedAlbumStyles(unittest.TestCase):
    def test_all_album_styles_load_with_their_fonts(self):
        custom = af.load_styles(af.ROOT / "covers.json", only_custom=True)
        names = [s.name for s in custom]
        self.assertEqual(names, ["Sweetboy", "Bairan", "blond", "French Exit", "Ballads 1", "Nectar", "DAMN.", "SOUR"])
        allstyles = af.load_styles(af.ROOT / "covers.json")
        self.assertEqual(allstyles[0].name, "Sweetboy")         # custom styles come first
        by = {s.name: s for s in custom}
        self.assertTrue(by["SOUR"].face_layout and by["SOUR"].mode == "cutout")
        if af.PILImage is not None and af.resolve_font("Times New Roman.ttf"):
            self.assertEqual(by["DAMN."].title_font_file.name, "Times New Roman.ttf")


@unittest.skipIf(os.environ.get("ALBUM_SKIP_MODELS"), "ALBUM_SKIP_MODELS set")
class TestRealModels(unittest.TestCase):
    """Loads the real MediaPipe Tasks models (downloads them once) and runs them on a synthetic frame."""

    def test_tracker_and_segmenter_run(self):
        try:
            hand_path = af.ensure_model("hand_landmarker.task")
            seg_path = af.ensure_model("selfie_segmenter.tflite")
        except RuntimeError as e:
            self.skipTest(f"models unavailable (offline?): {e}")
        tracker, seg = af.HandTracker(hand_path), af.Segmenter(seg_path)
        try:
            rgb = cv2.cvtColor(synthetic_frame(), cv2.COLOR_BGR2RGB)
            for ts in (0, 0, 5):          # equal timestamps must not crash (kept strictly increasing)
                hands = tracker.detect(rgb, ts)
                mask = seg.segment(rgb, ts)
            self.assertIsInstance(hands, list)
            self.assertEqual(mask.shape, (H, W))
            self.assertTrue(0.0 <= float(mask.min()) and float(mask.max()) <= 1.0)
            seg.invert = True
            self.assertTrue(np.allclose(seg.segment(rgb, 10), 1.0 - mask, atol=0.2))
        finally:
            tracker.close()
            seg.close()

    def test_face_tracker_runs(self):
        try:
            path = af.ensure_model("face_landmarker.task")
        except RuntimeError as e:
            self.skipTest(f"model unavailable (offline?): {e}")
        ft = af.FaceTracker(path)
        try:
            rgb = cv2.cvtColor(synthetic_frame(), cv2.COLOR_BGR2RGB)
            self.assertIsInstance(ft.detect(rgb, 0), list)
            self.assertIsInstance(ft.detect(rgb, 0), list)       # same timestamp: kept increasing
        finally:
            ft.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
