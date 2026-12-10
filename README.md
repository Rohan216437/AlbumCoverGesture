# Album Cover Hand Filter

A real-time webcam toy. Hold up both hands and a green box appears between them. Pinch thumb + index on **both** hands at the same time and the box turns into a **live album-cover-style filter** at that spot. The camera keeps showing through the cover's window (or your cut-out silhouette), styled like the cover. Place as many as you like. They stack, and the newest one goes on top.

Built with Python, OpenCV and the MediaPipe **Tasks** API (`HandLandmarker` + `ImageSegmenter`).

---

## Setup (macOS, Python 3.10–3.12)

```bash
cd AlbumCoverGesture
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python album_filter.py
```

On first run, the two models are downloaded into `./models/`:

| file | used for |
|---|---|
| `hand_landmarker.task` | hand tracking (always) |
| `selfie_segmenter.tflite` | person cutout (only loaded if a `cutout` style exists) |

Check that everything works without a webcam:

```bash
python test_album_filter.py                     # all tests, including loading the real models
ALBUM_SKIP_MODELS=1 python test_album_filter.py # pure logic only, fully offline
```

## How to use it

1. Raise both hands, palms to the camera. Each hand's corner is the midpoint between its thumb tip and index tip, so the corner stays put while you pinch.
2. A green box follows your hands, labelled `next: <style>`. The box turns orange if it is too small (under 60 px).
3. Pinch on **both** hands. The corner dots turn yellow. Hold for 3 frames and a white flash means the cover is placed.
4. Release the pinch before the next click. There is also a 1 s cooldown.
5. Each click uses the next style in the list.

## Controls

| key | action |
|---|---|
| `q` / `Esc` | quit |
| `space` | place a cover with the current box (centred default box if no hands are visible) |
| `n` / `p` | next / previous style |
| `u` | undo last cover |
| `c` | clear all covers |
| `f` | freeze / unfreeze the last cover (stops its live update) |
| `i` | invert the segmentation mask (if person/background come out swapped) |
| `h` | show / hide hand landmark dots |
| `s` | save a screenshot to `./screenshots/` (no help bar or HUD) |

## Command-line options

```
--camera N        camera index (default 0)
--width / --height  output size (default 1280x720; the camera image is centre-cropped, not stretched)
--styles PATH     covers.json to load (default: ./covers.json if present)
--only-custom     use only the styles from covers.json
--no-mirror       don't mirror the feed
--record out.mp4  record the output (covers + live box, without the HUD)
--pick-slot IMG   helper: select the live area of a cover image, print its slot
```

---

## Built-in styles (all original)

| name | look |
|---|---|
| Paper Window | off-white paper card, grainy photo window, lowercase title, barcode + tag |
| Pixel Frame | pixelated portrait in a gold frame on crimson |
| Lilac Cutout | you, cut out onto flat lilac, with sparkle stickers (square) |
| Dusk Duotone | full-bleed navy/peach duotone + grain + caps title |
| Haze Cutout | posterized cutout on a hazy blue gradient |

No real album artwork is bundled. Add your own (below).

## Adding your own cover

1. Put the image in `./covers/`, e.g. `covers/my_cover.png`.
2. Find where the live camera should show through:
   ```bash
   python album_filter.py --pick-slot covers/my_cover.png
   ```
   Drag a rectangle, press **Enter**, and it prints something like `"slot": [0.1823, 0.2104, 0.6311, 0.5502]`.
3. Add an entry to `covers.json`. Paths are relative to the JSON file:
   ```json
   {
     "styles": [
       {
         "name": "My Cover",
         "image": "covers/my_cover.png",
         "aspect": 1.0,
         "slot": [0.1823, 0.2104, 0.6311, 0.5502],
         "effect": ["grain"], "grain": 12
       }
     ]
   }
   ```
4. Restart the app. If a referenced file is missing, that style is skipped with a warning, and the app still starts.

The shipped `covers.json` has two working examples using the original placeholder art in `covers/`:
- **Example Window**: an image with a b/w + grain photo window
- **Example Cutout**: a gradient background, a person cutout, and a transparent PNG overlay with title and stars

### Style keys

| key | meaning | default |
|---|---|---|
| `name` | shown in the HUD | — |
| `mode` | `"window"` (camera shows through the slot at the same screen position) or `"cutout"` (your segmented silhouette is composited over the background/image) | `"window"` |
| `background` | `"#hex"` or `["#top", "#bottom"]` vertical gradient | `#202020` |
| `image` | cover image, resized to the box; PNG alpha is composited over `background` | — |
| `slot` | `[x, y, w, h]` normalised inside the cover: where the live camera appears (also the cutout area) | `[0,0,1,1]` |
| `slot_border`, `slot_border_width` | frame colour around the slot; width as a fraction of cover width | none, `0.012` |
| `effect` | string or list, applied in order: `pixelate`, `grain`, `bw`, `duotone`, `blur`, `posterize` | none |
| `pixel_blocks` | blocks across the slot for `pixelate` | 16 |
| `grain` | noise sigma for `grain` | 18 |
| `duotone` | `["#shadows", "#highlights"]` | — |
| `blur_radius` | for `blur` | 6 |
| `levels` | for `posterize` | 4 |
| `texture` | static grain baked into the background (paper feel) | 0 |
| `title`, `title_color`, `title_pos` `[cx, cy]`, `title_size` (fraction of height), `title_font` (`simplex`/`duplex`/`triplex`/`complex`/`script`) | text; auto-shrunk to 90 % of cover width | — |
| `overlay` | transparent PNG resized to the cover, drawn on top of everything (labels, stickers, lettering) | — |
| `aspect` | e.g. `1.0` = square, fitted and centred inside your hand box | free |
| `decor` | extra vector bits: `{"type":"barcode","pos":[cx,cy],"size":[w,h]}`, `{"type":"label","text":"SIDE A","pos":[cx,cy],"size":0.03,"color":"#fff","bg":"#000"}`, `{"type":"sparkles","count":12,"area":[x,y,w,h],"size":0.03,"colors":[...],"seed":1}` | — |

Tip: lettering looks much better as an `overlay` PNG made in any image editor than as `title` (OpenCV only has Hershey fonts).

---

## Troubleshooting

**Black window / "Could not read from the camera"**
- macOS: **System Settings → Privacy & Security → Camera**. Enable the app you launched from (Terminal, iTerm, **Visual Studio Code**), then **quit and reopen** it. When launched from VS Code's terminal, VS Code is the app that needs permission.
- Try `--camera 1`. iPhone Continuity Camera or a virtual camera may have taken index 0.
- Close Zoom, FaceTime, Photo Booth, or browser tabs that hold the camera.

**Cutout shows the room instead of me** (person and background swapped)
- Press `i` to invert the mask. The HUD shows `mask INVERTED`.

**Hands flicker or the pinch doesn't register**
- Light your hands from the front. A bright window behind you is the worst case.
- Keep palms facing the camera, fingers spread, with the whole hand in frame, wrist included. The pinch ratio is measured against the wrist-to-knuckle distance.
- A plain background behind your hands helps a lot.
- Press `h` to see the landmarks. If the dots jump around, the tracker is struggling with the lighting.
- If the two hands overlap, tracking swaps or drops one. Keep them apart.

**Slow / low FPS**
- Use `--width 960 --height 540`.
- Cutout styles run the segmenter each frame. Freeze covers you're done with (`f`); a frozen cover costs nothing. Covers fully hidden under newer ones are skipped automatically. At most 24 covers are kept (the oldest are dropped).

**Model download fails** (offline / SSL)
- Download the two URLs in `MODEL_URLS` at the top of `album_filter.py` manually into `./models/`.

## Files

```
album_filter.py        the app (HandTracker, Segmenter, Gesture, Sticker, Style + effects, App)
test_album_filter.py   headless tests (synthetic frames + fake landmarks; one test loads the real models)
covers.json            sample custom styles (window + cutout)
covers/                your cover images (ships with two original placeholder images)
models/                downloaded MediaPipe models (auto)
screenshots/           saved with `s`
```
