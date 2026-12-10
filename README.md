# Guitar String Visualizer Studio

A Python music visualizer and Flask studio dashboard that turns a guitar recording into a video of six strings that are plucked by the notes actually played. Notes are detected with `basic-pitch`, each is assigned to a string, and the played strings ring and glow over your artwork. The look is deliberately restrained for YouTube: six metal strings in a compact band like a guitar neck, a steady background with a slow drift, and nothing that flashes or pumps with the music. Rendering runs on the GPU (OpenGL) by default and falls back to a CPU renderer when no GPU is available.

---

## Output: before and after

Same song. Before, neon lines spread over the whole picture wobbled all the time with band energy; now the strings sit together clear of the title, and only the ones being played ripple and light up.

![Before and after, horizontal](assets/before_after_horizontal.png)
![Before and after, vertical](assets/before_after_vertical.png)

---

## Web studio screenshots

**Studio**

![Studio](docs/screenshots/01-studio.png)

**String geometry controls**

![String geometry controls](docs/screenshots/02-string-geometry-controls.png)

**Render and palette controls**

![Render and palette controls](docs/screenshots/03-render-and-palette-controls.png)

**Preview frame**

![Preview frame](docs/screenshots/04-preview-frame.png)

**Preview at full size**

![Preview at full size](docs/screenshots/05-preview-fullsize.png)

**Classic palette**

![Classic palette](docs/screenshots/06-classic-palette.png)

**Wider strings, brighter background**

![Wider strings, brighter background](docs/screenshots/07-wide-strings-brighter-background.png)

**Vertical preview**

![Vertical preview](docs/screenshots/08-vertical-preview.png)

**Preview clip**

![Preview clip](docs/screenshots/09-preview-clip.png)

**Studio log stream**

![Studio log stream](docs/screenshots/10-studio-log-stream.png)

---

## How it works

1. **Note detection** (`notes.py`): `basic-pitch` finds every note with onset, offset, pitch and velocity. Detections that are both quiet and very short are dropped as likely false positives (`analysis.py`).
2. **String assignment** (`fretting.py`): the same pitch is playable on several strings, so a dynamic programme picks the fingering that minimises hand movement and stretch across the piece, never putting two simultaneous notes on one string. `--tuning` and `--capo` adapt it to other setups. This is an estimate: the audio can't reveal the real fingering.
3. **String motion** (`physics.py`): each note sets its string ringing as a standing wave that dies away while the note sounds and is damped when it ends. Pitch shows as the length of the ripples (long for low notes, short for high ones), their speed and the glow colour. It is a pure function of time, so any frame can be rendered independently (`python physics.py` runs a self-check).
4. **Rendering**: the GPU renderer draws the strings in a fragment shader as lit metal wires (bronze for the wound strings, steel for the plain ones) that cast a soft shadow on the picture, with motion blur while they move and a white-hot core with a coloured glow while they ring. The CPU renderer is a simpler fallback with the same layout and motion (`renderer.string_layout`): flat metal, no shadow.
5. **Colours** (`scene.py`): the string colours are taken from the picture (a smooth low-to-high-note gradient of its dominant hues).
6. **Sync** (`sync.py`): when the video carries a different recording than the one analysed, the offset between them is measured and applied.

### Modules
| File | Role |
|---|---|
| `visualizer.py` | CLI entry point: analysis, renderer choice, CPU worker pool, encoding |
| `gpu_renderer.py`, `shaders/` | OpenGL renderer (strings, bloom, composite) |
| `renderer.py`, `effects.py` | Shared string layout and colours, CPU strings and glow, background drift, title |
| `notes.py`, `fretting.py`, `features.py`, `analysis.py`, `cache.py` | Note detection, fingering, loudness/transient curves, caching |
| `physics.py` | Motion of the six strings |
| `scene.py`, `sync.py`, `encoding.py` | Artwork palette and optional light sources, audio alignment, shared encoder settings |
| `debug_overlay.py` | Piano-roll overlay and spectrogram check for note detection |
| `app.py`, `templates/index.html` | Web studio |

---

## Getting started

### Prerequisites
1. **Python** 3.8+ (developed on 3.12).
2. **FFmpeg** in your `PATH` (`ffmpeg -version`). NVENC is used for encoding when available.
3. For the GPU renderer: a GPU with OpenGL 3.3 and `moderngl` (in `requirements.txt`).

### Install
```bash
pip install -r requirements.txt
pip install --no-deps basic-pitch==0.4.0 pretty_midi mir_eval mido resampy
```
`basic-pitch` normally pulls in TensorFlow, which has no Python 3.12 build; the second line installs it without dependencies and runs its bundled ONNX model through `onnxruntime` instead. Note detection is required: without it the tool stops with this install hint.

### Web studio
```bash
python app.py
```
Open **http://127.0.0.1:5000**. Besides the layout controls it has a renderer selector (Auto / GPU / CPU), frame rate, string colours (artwork or classic), an artwork-lights slider (off by default), and two previews: **Preview Frame** (a still at the chosen time) and **Preview Clip** (a few seconds of video, to judge the motion).

### Command line
```bash
python visualizer.py \
  --audio "Audio/Guitar_Track.mp3" \
  --output-audio "Audio/Full_Mix_Track.mp3" \
  --background "Image/Background.png" \
  --output "Video/output.mp4" \
  --orientation both \
  --fade-in 2 --fade-out 4 \
  --title "Song Title" --subtitle "Guitar Cover"
```
`--audio` should be a clean guitar-only recording: note detection on a full mix picks up bass and drums as wrong low-string notes. `--output-audio` is what the viewer hears.

---

## Options

### Renderer and encoding
- `--renderer auto|gpu|cpu`: `auto` uses the GPU when an OpenGL context can be created, otherwise the CPU renderer. `GSV_DISABLE_GPU=1` has the same effect as the GPU being unavailable. `--preview` (live window) needs the CPU renderer.
- `--fps`: 60 by default on the GPU, fixed at 30 on the CPU.
- `--encoder auto|nvenc|x264`: with the GPU renderer `auto` is NVENC when available; with the CPU renderer `auto` is x264, so it stays off the GPU (`--encoder nvenc` overrides).
- `--gpu auto|nvidia|default`: on hybrid-graphics Windows laptops OpenGL defaults to the integrated GPU; `auto`/`nvidia` steer it to the discrete NVIDIA GPU for this process only, `default` leaves the system choice.
- `--num-workers N`: CPU renderer processes; the default is about the physical core count minus one (more was measured slower).

### Look
- `--palette auto|classic`: string colours from the artwork, or the fixed violet-to-gold ramp.
- `--scene-strength 0..2` (default 0 = off): make the artwork's own light sources (lamps, lit windows) glow with the music. It changes the brightness of parts of the picture, so keep it low. `--scene-debug out.png --background art.png` writes an image of the detected light sources for a new picture.
- `--string-spacing` (1.0 = compact band, about 3.3 = spread over the whole frame), `--string-offset-x/-y` (the band sits low in a wide video and in the middle of a tall one; move it clear of your title), `--string-opacity`, `--fade-top/-left/-right`, `--opacity-top/-left/-right`, `--bg-dim`, `--vignette-strength`, `--string-direction`, `--fade-in/-out`, `--title`, `--subtitle`. Strings always run edge to edge, also when offset along their own axis.

### Audio and timing
- `--sync auto|off`, `--sync-offset-ms N`: with `--output-audio`, the offset between the two recordings is measured by cross-correlation and the visuals are shifted to match what is heard (auto by default). Typical DAW exports differ by tens to hundreds of milliseconds.
- `--tuning E2,A2,D3,G3,B3,E4`, `--capo N`: string assignment for other tunings.
- `--no-cache`: ignore the `.cache/` analysis results.

### Iteration and debugging
- `--clip-start S --clip-duration D`: render only an excerpt (fades off).
- `--preview-only out.png [--preview-time S]`: write one frame and exit.
- `--debug-overlay`: draw the detected notes as a piano roll coloured by string. `--note-check out.png` writes a spectrogram with the notes drawn over it, to judge detection by eye.
- `--orientation horizontal|vertical|both|auto`, `--background-vertical`, `--gui` (progress lines for the web studio).

---

## Performance (1080p, RTX 3050 Laptop / Ryzen 7 4800H)
| | Speed |
|---|---|
| GPU renderer (60 fps, NVENC) | ~100 frames/s |
| CPU renderer (30 fps) | ~15-20 frames/s |

---

## Limits
- String assignment is estimated from pitch alone. Chords look right even when the exact string choice differs from what was played.
- Note detection can miss quiet low notes and can add stray notes on noisy or heavily processed recordings; check with `--note-check`.
- The motion is a picture of the sound, not a simulation: real strings move too little and too fast to see, so the ripples are enlarged and slowed down.
- The original band-energy animation was removed; it is in the first git commit if you need it.
