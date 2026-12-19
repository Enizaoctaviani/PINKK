# Pink Serenity

An animated watercolor desktop wallpaper for **Lively Wallpaper** on Windows 11.

A quiet spring afternoon melts into a warm pink sunset: a large cherry blossom tree frames the left side, a flower-filled meadow and winding path lead the eye to a small countryside cottage, and layered pastel hills fade into the distance. Petals drift, blossom clusters sway, clouds roll slowly across the sky, and a few butterflies wander through the flowers.

![Pink Serenity preview](preview.jpg)

## Highlights

- **Hand-painted look** — original watercolor-style artwork built from layered washes, pigment granulation, irregular brush edges, alpha-blended overlays and cold-press paper grain.
- **Pink-first palette** — cherry blossom, blush, rose quartz, dusty rose and warm peach, supported by lavender, cream and soft sage.
- **Gentle motion** — 27 drifting petals, 4 occasional butterflies, 10 chimney-smoke puffs, 3 swaying canopy layers, 2 foreground flower layers, 2 independently drifting cloud layers and a slow breathing sunset glow.
- **Flicker-free single-canvas rendering** — the entire scene, including the warm sunset glow, is composited inside one 1920×1080 canvas. There are no full-screen CSS `mix-blend-mode` layers, so the wallpaper presents one synchronized frame at a time.
- **Desktop-friendly performance** — rendered at a 30 FPS cap with deadline-based frame pacing, only visible content is animated, and rendering pauses when the page is hidden or Lively suspends playback.
- **Fully offline** — no frameworks, no fonts, no APIs, no remote images and no build step. Every asset is stored locally.
- **Responsive 16:9 framing** — the composition scales to fill any window or monitor without distorting the artwork; extra space on non-16:9 displays is cropped evenly.
- **Reduced-motion aware** — when the OS requests reduced motion, the scene shows a single still frame and the CSS stage fade is disabled.

## Use with Lively Wallpaper (Windows 11)

1. Install [Lively Wallpaper](https://www.rocksdanister.com/lively/).
2. Open Lively and choose **Add Wallpaper** (or drag and drop the project folder / a zip of this folder onto Lively).
3. Select `index.html` if Lively asks for a file. Lively reads `LivelyInfo.json`, the web wallpaper entry point `index.html`, and `preview.jpg` as the library thumbnail.
4. Pick **Pink Serenity** in your library and set it as the desktop wallpaper.

When distributing the wallpaper, zip the contents of this folder (not the parent folder) and import the zip into Lively.

### Preview without Lively

Open `index.html` directly in a modern browser, or serve the folder locally:

```powershell
python -m http.server 8123 --bind 127.0.0.1
# then open http://127.0.0.1:8123/
```

Press `F11` for full screen. No server or internet connection is required for Lively or for opening the file directly.

## Project structure

```text
hayalan/
├── index.html                  # Wallpaper entry point
├── style.css                   # 16:9 stage, ready/pause states, no blend layers
├── script.js                   # Canvas compositor, animation loop, lifecycle handling
├── LivelyInfo.json             # Lively library metadata
├── preview.jpg                 # 1920×1080 still preview / Lively thumbnail
├── assets/
│   ├── backgrounds/
│   │   ├── sky_base.png        # Painted sunset sky
│   │   └── landscape_base.png  # Hills, meadow, path, cottage, trunk and distant trees
│   ├── trees/
│   │   ├── canopy_back.png     # Swaying cherry blossom layers
│   │   ├── canopy_mid.png
│   │   └── canopy_front.png
│   ├── flowers/
│   │   ├── foreground_left.png # Swaying foreground wildflowers
│   │   └── foreground_right.png
│   ├── clouds/
│   │   ├── cloud_layer_far.png # Seamlessly wrapped, independently drifting strips
│   │   └── cloud_layer_near.png
│   ├── particles/
│   │   ├── petal_01.png … petal_08.png
│   │   └── butterfly_01.png … butterfly_04.png
│   └── textures/
│       └── paper_grain.png     # Cold-press paper tile (used by tools, baked into art)
├── tools/
│   ├── generate_art.py         # Paints the sky, cloud strips and shared helpers
│   ├── generate_landscape.py   # Paints hills, meadow, path, cottage and tree trunk
│   └── generate_overlays.py    # Paints canopy, foreground, petals, butterflies, paper
└── README.md
```

`tools/` is only needed for regenerating or customizing artwork; the wallpaper itself never runs Python.

## How the animation is rendered

`script.js` composites the scene into a single 1920×1080 canvas in this order:

1. Painted sky
2. Far and near cloud strips (wrapped horizontally, different speeds)
3. Soft breathing sunset glow (a small, normal-blended canvas sprite)
4. Painted landscape base
5. Soft chimney smoke
6. Three cherry-blossom canopy layers rotating around the trunk base
7. Two foreground flower layers swaying around the bottom edge
8. Butterflies and drifting petals

Everything is drawn into that one canvas. The previous full-screen CSS `mix-blend-mode` layers (color wash, sun glow, vignette, paper grain) were removed because they forced the browser compositor to re-blend the whole screen on every frame and could flicker on dual-GPU laptops. The painterly texture and granulation are already baked into the generated artwork, and the sunset glow is a single localized sprite blended normally inside the canvas.

### Performance notes

- The render loop targets 30 FPS using deadline scheduling (`nextFrameTime`) so frames land evenly instead of drifting with `requestAnimationFrame` jitter.
- The canvas is created with `{ alpha: false }` and no `desynchronized` hint, letting the browser present frames in sync with the display/compositor.
- There are no full-screen CSS blend layers, no per-frame allocations, timers, network requests or DOM mutations in the render loop.
- Rendering stops on `visibilitychange`, `pagehide` and Lively's `livelyWallpaperPlaybackChanged` hook (`--pause-event true` in `LivelyInfo.json`).
- `prefers-reduced-motion` is respected at load time and when the setting changes.
- Particle budgets are intentionally small so the wallpaper stays light on integrated graphics such as AMD Radeon Graphics.

## Customizing

- **Motion feel:** edit `TARGET_FPS`, `CLOUDS` speeds, `CANOPY` / `FOREGROUND` sway amplitudes and periods, `PETAL_ZONES`, or the butterfly lifecycle in `script.js`.
- **Ambient glow:** edit `makeGlowSprite()`, `drawSunsetGlow()` and the sprite rectangle in `script.js`.
- **Artwork and palette:** edit the palettes and drawing routines in `tools/`, then regenerate with Python 3.10+ and `Pillow` + `NumPy`:

```powershell
python tools/generate_art.py          # sky + clouds
python tools/generate_landscape.py    # landscape base
python tools/generate_overlays.py     # canopy, foreground, petals, butterflies, paper
python tools/generate_overlays.py preview
```

`generate_overlays.py preview` writes a still composite to `assets/backgrounds/_preview_full.jpg`, which is useful for checking composition before updating `preview.jpg`.

## Credits

Artwork, animation and code were created locally for **Pink Serenity / Eniza**. All visual assets are original procedurally painted images stored inside this project; no third-party stock images, fonts or runtime libraries are used.
