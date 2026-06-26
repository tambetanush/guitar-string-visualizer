# Guitar String Visualizer Studio

A production-quality Python music visualizer and Flask studio dashboard that simulates six realistic vibrating guitar strings driven by real-time audio frequency bands. The application extracts fundamental frequencies and their harmonics using `librosa` and displays standing-wave oscillations using `OpenCV`, `NumPy`, and `FFmpeg` for high-performance rendering.

---

## 📸 Output & Studio Preview

### Dynamic Spectral Gradients & Glow
The strings dynamically morph between cool neon hues (Deep Purple to Aqua Blue) and energetic hues (Hot Magenta to Bright Orange) based on frequency band energy and transient plucks.
![Dynamic Neon Gradients](assets/neon_gradients_glow.png)

### Vibration-Reactive Sparkle Trails & Studio Controls
Vibrating strings emit glowing, decaying embers (string dust particles) from peak displacement positions, giving a premium, cinematic depth.
![Sparkle Trails and UI controls](assets/fade_transitions_studio.png)

### Fine-tuned Positioning & Custom Offsets
Full custom controls let you adjust spacing, vertical/horizontal offsets, side gradients, and string rendering direction.
![String Detail Preview](assets/sparkle_trails_detail.png)

---

## 🌟 Features

### 🎸 Advanced Physics & Audio Analysis
- **STFT Harmonic Extraction**: Uses Short-Time Fourier Transform (STFT) to analyze the six standard guitar strings (E2, A2, D3, G3, B3, E4) along with their first 3 harmonics.
- **Physical Standing Wave Simulation**: Models string behavior using multi-mode harmonics:
  $$y(x, t) = \sum_{m=1}^{3} A_m(t) \sin\left(\frac{m \pi x}{L}\right) \sin(2\pi f_{v, m} t + \phi_m)$$
- **Vibe-Scale Amplification**: String amplitudes and bounce are dynamically scaled by transient note onsets.

### 🎨 Cinematic Visuals & Rendering
- **Dynamic Spectral Colors & Gradients**: String segments dynamically blend and morph between multiple neon palettes depending on the pitch and intensity of the plucks.
- **Vibration-Reactive Sparkle Trails (String Dust)**: Emits glowing white-hot core particles from peak vibration nodes that drift and decay over time.
- **Floating Bokeh Particles**: A stateless 3D particle system that reacts to audio transients with sudden wind drift, speed boosts, and brightness pulses.
- **Temporal Motion Blur**: Blends sequential frames dynamically to smooth out high-frequency vibrations.
- **Camera Parallax Wobble**: Simulates organic camera drift by panning the background, strings, and dust layers at different depths.

### 🎛️ Transitions & Audio Routing
- **Dual-Track Audio Support**: Analyze one clean track (guitar only) for string vibration data, but mux a different fully mastered track (guitar + beats) into the final output video.
- **Start/End Fades**: Set smooth video fade-to-black and audio fade-in/out transitions (0.0 to 15.0 seconds).
- **Decoupled String Orientation**: Force strings to render vertically or horizontally, independent of the background video format.

---

## 🛠️ Code Architecture

The project consists of the following core modules:
- **`audio.py`**: Handles audio loading, computed STFT/RMS, frequency-band mapping for the 6 strings, exponential smoothing, and interpolation to 30 FPS.
- **`effects.py`**: Manages background dimming, vignette overlays, camera wobble, motion blur, and the floating bokeh dust system.
- **`renderer.py`**: Implements standing-wave physics, segment-by-segment gradient coloring, sparkle trail generation, and Pillow-based modern typography overlays.
- **`visualizer.py`**: Entry-point CLI wrapper that orchestrates the parallel multiprocessing rendering loop and pipes raw frame buffers directly to FFmpeg.
- **`app.py`**: Flask web server backend that handles studio dashboard endpoints for live frame previews and video rendering log streams.

---

## 🚀 Getting Started

### Prerequisites
1. **Python**: 3.8+ (Tested on Python 3.12)
2. **FFmpeg**: Must be installed and available in your system `PATH`. Verify with:
   ```bash
   ffmpeg -version
   ```

### Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   cd "Guitar String Visualizer"
   ```
2. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```

### 🖥️ Running the Web Studio Dashboard
Launch the local web dashboard for interactive editing and previews:
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:5000`** to configure settings, generate instant previews, and render full videos.

---

## ⌨️ CLI Usage

You can also run the rendering pipeline directly from the command line:

```bash
python visualizer.py \
  --audio "Audio/Guitar_Track.mp3" \
  --output-audio "Audio/Full_Mix_Track.mp3" \
  --background "Image/Background.png" \
  --output "Video/output.mp4" \
  --orientation vertical \
  --fade-in 3.0 \
  --fade-out 4.0 \
  --title "Acoustic Session" \
  --subtitle "Studio Visualizer Showcase"
```

### Key Arguments
- `--audio` (Required): Path to the input audio for string simulation.
- `--output-audio` (Optional): Path to the audio file for the final video output track.
- `--background` (Required): Path to the background image.
- `--output` (Required): Destination path for the `.mp4` video.
- `--orientation` (Optional): `horizontal`, `vertical`, `both`, or `auto`.
- `--fade-in` / `--fade-out` (Optional): Video/audio fade duration in seconds (0.0 to 15.0).
- `--string-direction` (Optional): `horizontal`, `vertical`, or `auto`.
- `--preview` (Optional): Displays a real-time rendering playback window.
