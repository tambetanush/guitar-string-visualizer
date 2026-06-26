import os
import sys
import argparse
import subprocess
import time
import cv2
import numpy as np
from tqdm import tqdm
import multiprocessing

from audio import analyze_audio
from effects import (
    DustSystem,
    prepare_background,
    crop_and_warp_background,
    apply_vignette_and_dim,
    get_camera_drift,
    apply_bloom_glow,
    apply_motion_blur
)
from renderer import render_strings, render_text_overlay

FPS = 30

def render_single_frame(task_args):
    """
    Stateless frame renderer executed inside worker processes.
    Renders crop, vignette, strings, bloom, particles, and typography for a single frame.
    """
    (frame_idx, width, height, orientation, prepared_bg,
     harmonics_history, onset_val, rms_val, title, subtitle, dust_system,
     string_opacity, fade_top, opacity_top, bg_dim, vignette_strength,
     string_spacing, string_offset_x, string_offset_y,
     fade_left, opacity_left, fade_right, opacity_right, string_direction,
     fade_in, fade_out, total_frames) = task_args
    
    harmonics_at_t = [harmonics_history[i][0] for i in range(6)]
    
    t = frame_idx / float(FPS)
    
    # A. Camera drift parallax offsets
    dx, dy = get_camera_drift(frame_idx, fps=FPS)
    bg_shift_x = 0.15 * dx
    bg_shift_y = 0.15 * dy
    # Warp background (breathing wobble scale + rotation + translation drift) directly on the base size
    frame = crop_and_warp_background(prepared_bg, width, height, bg_shift_x, bg_shift_y, frame_idx, fps=FPS)
    
    # B. Vignette & dynamic dim (exposure pulses subtly with loudness)
    dynamic_dim = min(1.0, max(0.0, bg_dim + 0.10 * rms_val))
    frame = apply_vignette_and_dim(frame, dim_factor=dynamic_dim, vignette_strength=vignette_strength)
    
    # Resolve decoupled string direction (matches video format if 'auto')
    resolved_string_direction = string_direction
    if string_direction == "auto":
        resolved_string_direction = orientation
        
    # C. Render vibrating strings onto separate canvas
    strings_canvas = render_strings(width, height, t, harmonics_at_t, resolved_string_direction, dx, dy, onset_val=onset_val,
                                    string_spacing=string_spacing, string_offset_x=string_offset_x, string_offset_y=string_offset_y,
                                    harmonics_history=harmonics_history)
    
    # D. Apply bloom glow scaled by RMS loudness (fixes invisible strings bug) and vertical/horizontal gradient opacity settings
    apply_bloom_glow(frame, strings_canvas, rms_val=rms_val,
                     string_opacity=string_opacity, fade_top=fade_top, opacity_top=opacity_top,
                     fade_left=fade_left, opacity_left=opacity_left, fade_right=fade_right, opacity_right=opacity_right)
    
    # E. Draw floating particles (stateless wrapping using frame_idx)
    dust_system.draw(frame, frame_idx, dx, dy, onset_val=onset_val)
    
    # F. Overlay centered title and subtitle/lyrics
    frame = render_text_overlay(frame, title, subtitle, orientation)
    
    # G. Apply start/end fade-to-black transitions
    total_duration = total_frames / float(FPS)
    fade_factor = 1.0
    if fade_in > 0.0 and t < fade_in:
        fade_factor = t / fade_in
    elif fade_out > 0.0 and t > total_duration - fade_out:
        fade_factor = (total_duration - t) / fade_out
        
    fade_factor = min(1.0, max(0.0, fade_factor))
    if fade_factor < 1.0:
        frame = (frame.astype(np.float32) * fade_factor).astype(np.uint8)
        
    return frame_idx, frame


def render_video(orientation, audio_path, bg_path, output_path, title, subtitle, preview_enabled, audio_data, num_workers, gui_enabled=False,
                 string_opacity=1.0, fade_top=0.0, opacity_top=0.0, bg_dim=0.8, vignette_strength=0.4,
                 string_spacing=1.0, string_offset_x=0.0, string_offset_y=0.0,
                 fade_left=0.0, opacity_left=0.0, fade_right=0.0, opacity_right=0.0, string_direction='auto',
                 output_audio=None, fade_in=0.0, fade_out=0.0):
    """
    Renders a single visualizer video by orchestrating a parallel rendering process pool.
    """
    if orientation == "horizontal":
        width, height = 1920, 1080
    else:
        width, height = 1080, 1920
        
    print(f"\n>>> Starting Parallel Render: {orientation.upper()} ({width}x{height})")
    print(f"    Background Image : {bg_path}")
    print(f"    Output Video File: {output_path}")
    print(f"    Parallel Workers : {num_workers}")
    print(f"    String Opacity   : {string_opacity} (Top Fade: {fade_top}, Top Opacity: {opacity_top})")
    print(f"    Background Dim   : {bg_dim} (Vignette Strength: {vignette_strength})")
    print(f"    String Spacing   : {string_spacing} (Offset X: {string_offset_x}, Offset Y: {string_offset_y})")
    print(f"    Horizontal Fade  : Left: {fade_left} ({opacity_left}), Right: {fade_right} ({opacity_right})")
    print(f"    String Direction : {string_direction}")
    print(f"    Output Audio File: {output_audio or 'Same as input'}")
    print(f"    Transitions      : Fade-In: {fade_in}s, Fade-Out: {fade_out}s")
    
    # 1. Load and prepare background image
    bg_img = cv2.imread(bg_path)
    if bg_img is None:
        print(f"Error: Could not load background image: {bg_path}")
        return False
        
    # Crop-to-fill background directly to exact target bounds (no pre-zoom padding)
    prepared_bg = prepare_background(bg_img, width, height)
    
    # 2. Initialize systems
    dust_system = DustSystem(num_particles=80, width=width, height=height)
    prev_frame = None
    total_frames = audio_data['total_frames']
    
    # Resolve actual audio path to mux
    mux_audio = output_audio if (output_audio and os.path.exists(output_audio)) else audio_path
    
    # 3. Setup FFmpeg piped stream
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        
    ffmpeg_log_path = os.path.join(out_dir, f"ffmpeg_{orientation}.log")
    ffmpeg_log = open(ffmpeg_log_path, "w")
    
    ffmpeg_cmd = [
        'ffmpeg',
        '-y',
        '-f', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}',
        '-r', str(FPS),
        '-i', '-',
        '-i', mux_audio
    ]
    
    # Calculate audio filters for fading if requested
    total_duration = total_frames / float(FPS)
    audio_filters = []
    if fade_in > 0.0:
        audio_filters.append(f"afade=t=in:ss=0:d={fade_in}")
    if fade_out > 0.0:
        fade_out_start = max(0.0, total_duration - fade_out)
        audio_filters.append(f"afade=t=out:st={fade_out_start}:d={fade_out}")
        
    if audio_filters:
        ffmpeg_cmd.extend(['-af', ','.join(audio_filters)])
        
    ffmpeg_cmd.extend([
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'medium',
        '-crf', '18',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-shortest',
        '-map', '0:v',
        '-map', '1:a',
        output_path
    ])
    
    try:
        process = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=ffmpeg_log,
            stderr=ffmpeg_log
        )
    except FileNotFoundError:
        print("Error: FFmpeg was not found in your system PATH. Please install FFmpeg and try again.")
        ffmpeg_log.close()
        return False
        
    # 4. Preview Window setup
    preview_win_name = f"Guitar Visualizer - Preview ({orientation})"
    if preview_enabled:
        cv2.namedWindow(preview_win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_win_name, width // 2, height // 2)
        
    # 5. Pack arguments for process pool workers
    tasks = []
    for k in range(total_frames):
        harmonics_history = []
        for i in range(6):
            str_history = []
            for m in range(20):
                k_e = max(0, k - m)
                str_history.append(audio_data['strings_data'][i]['harmonics'][k_e])
            harmonics_history.append(str_history)
            
        onset_val = audio_data['onset_envelope'][k]
        rms_val = audio_data['rms'][k]
        tasks.append((
            k, width, height, orientation, prepared_bg,
            harmonics_history, onset_val, rms_val, title, subtitle, dust_system,
            string_opacity, fade_top, opacity_top, bg_dim, vignette_strength,
            string_spacing, string_offset_x, string_offset_y,
            fade_left, opacity_left, fade_right, opacity_right, string_direction,
            fade_in, fade_out, total_frames
        ))
        
    # 6. Parallel Execution Loop
    success = True
    try:
        # Spawn process pool
        with multiprocessing.Pool(processes=num_workers) as pool:
            # imap returns results in submission order, preserving sequence
            # chunksize=4 to balance core workload without excessive buffering
            frame_iterator = pool.imap(render_single_frame, tasks, chunksize=4)
            
            pbar = None if gui_enabled else tqdm(total=total_frames, desc=f"Rendering {orientation}", unit="frame")
            
            for k, (frame_idx, frame) in enumerate(frame_iterator):
                frame_start_time = time.time()
                
                # Apply motion blur sequentially on main thread (maintaining continuity)
                frame_blurred = apply_motion_blur(frame, prev_frame, mix_factor=0.70)
                prev_frame = frame_blurred.copy()
                
                # Stream frame bytes to FFmpeg
                process.stdin.write(frame_blurred.tobytes())
                
                # Bounded logging: print progress only every 100 frames for GUI integration
                if gui_enabled:
                    if frame_idx % 100 == 0 or frame_idx == total_frames - 1:
                        print(f"PROGRESS:{frame_idx}:{total_frames}", flush=True)
                else:
                    if pbar:
                        pbar.update(1)
                
                # Real-time preview window (capping display rate at 30 FPS)
                if preview_enabled:
                    cv2.imshow(preview_win_name, frame_blurred)
                    
                    elapsed = time.time() - frame_start_time
                    target_delay = (1.0 / FPS) - elapsed
                    delay_ms = max(1, int(round(target_delay * 1000.0)))
                    
                    key = cv2.waitKey(delay_ms) & 0xFF
                    if key == 27:  # ESC key
                        print("\n[Render Cancelled] ESC key pressed in preview window.")
                        pool.terminate()
                        process.kill()
                        success = False
                        break
            
            if pbar:
                pbar.close()
                        
    except IOError as e:
        print(f"\nError writing frame to FFmpeg pipe: {e}")
        print(f"Check the logs in {ffmpeg_log_path} for details.")
        success = False
    except KeyboardInterrupt:
        print("\nRendering interrupted by user.")
        process.kill()
        success = False
    finally:
        if preview_enabled:
            cv2.destroyWindow(preview_win_name)
        if process.stdin:
            process.stdin.close()
        process.wait()
        ffmpeg_log.close()
        
    if success and process.returncode == 0:
        print(f"Successfully generated: {output_path}")
        return True
    else:
        print(f"Render failed or was aborted. FFmpeg return code: {process.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Guitar String Music Visualizer (optimized for Shorts & Widescreen)")
    parser.add_argument("--audio", required=True, help="Path to input audio file (.wav or .mp3)")
    parser.add_argument("--background", required=True, help="Path to primary/horizontal background image (.png or .jpg)")
    parser.add_argument("--background-vertical", default=None, 
                        help="Optional separate vertical background image. Falls back to --background if not provided.")
    parser.add_argument("--output", required=True, help="Path to output video (.mp4)")
    parser.add_argument("--orientation", choices=["horizontal", "vertical", "both", "auto"], default="auto",
                        help="Video format: horizontal (16:9), vertical (9:16), both, or auto (aspect-ratio based). Default: auto.")
    parser.add_argument("--title", default="", help="Optional main title text overlay")
    parser.add_argument("--subtitle", default="", help="Optional subtitle/lyrics text overlay")
    parser.add_argument("--preview", action="store_true", help="Display real-time rendering preview window (30 FPS)")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Number of parallel rendering processes. Defaults to (CPU count - 2), min 1.")
    parser.add_argument("--gui", action="store_true", help="Enable clean progress logs printed every 100 frames for GUI integration.")
    parser.add_argument("--string-opacity", type=float, default=1.0, help="Base string opacity (0.0 to 1.0). Default: 1.0")
    parser.add_argument("--fade-top", type=float, default=0.0, help="Percentage height from top (0.0 to 1.0) to fade out strings. Default: 0.0")
    parser.add_argument("--opacity-top", type=float, default=0.0, help="Minimum opacity at the very top (0.0 to 1.0). Default: 0.0")
    parser.add_argument("--bg-dim", type=float, default=0.8, help="Background dimming factor (0.0 to 1.0). Default: 0.8")
    parser.add_argument("--vignette-strength", type=float, default=0.4, help="Strength of vignette dropoff (0.0 to 1.0). Default: 0.4")
    parser.add_argument("--string-spacing", type=float, default=1.0, help="String spacing scale (0.2 to 2.0). Default: 1.0")
    parser.add_argument("--string-offset-x", type=float, default=0.0, help="Horizontal offset of strings in pixels. Default: 0.0")
    parser.add_argument("--string-offset-y", type=float, default=0.0, help="Vertical offset of strings in pixels. Default: 0.0")
    parser.add_argument("--fade-left", type=float, default=0.0, help="Percentage width from left (0.0 to 1.0) to fade out strings. Default: 0.0")
    parser.add_argument("--opacity-left", type=float, default=0.0, help="Minimum opacity at left edge. Default: 0.0")
    parser.add_argument("--fade-right", type=float, default=0.0, help="Percentage width from right (0.0 to 1.0) to fade out strings. Default: 0.0")
    parser.add_argument("--opacity-right", type=float, default=0.0, help="Minimum opacity at right edge. Default: 0.0")
    parser.add_argument("--preview-only", default=None, help="Save a single static preview frame to this image path and exit.")
    parser.add_argument("--string-direction", choices=["horizontal", "vertical", "auto"], default="auto",
                        help="String rendering direction: horizontal, vertical, or auto (matching orientation). Default: auto.")
    parser.add_argument("--output-audio", default=None, help="Optional separate audio track path to mux into final video. Defaults to --audio.")
    parser.add_argument("--fade-in", type=float, default=0.0, help="Video & Audio fade-in duration at the start in seconds (0.0 to 15.0). Default: 0.0")
    parser.add_argument("--fade-out", type=float, default=0.0, help="Video & Audio fade-out duration at the end in seconds (0.0 to 15.0). Default: 0.0")
    
    args = parser.parse_args()
    
    # 1. Input Validation
    if not os.path.exists(args.audio):
        print(f"Error: Audio file not found: {args.audio}")
        sys.exit(1)
        
    if args.output_audio and not os.path.exists(args.output_audio):
        print(f"Error: Output audio file not found: {args.output_audio}")
        sys.exit(1)
        
    if not os.path.exists(args.background):
        print(f"Error: Background image not found: {args.background}")
        sys.exit(1)
        
    # Load background image to detect aspect ratio for auto-orientation
    bg_img = cv2.imread(args.background)
    if bg_img is None:
        print(f"Error: Could not load background image: {args.background}")
        sys.exit(1)
        
    h_bg, w_bg = bg_img.shape[:2]
    if args.orientation == "auto":
        args.orientation = "vertical" if h_bg > w_bg else "horizontal"
        print(f"[Auto-detect] Image dimensions are {w_bg}x{h_bg}. Selected orientation: {args.orientation.upper()}")
        
    if args.background_vertical and not os.path.exists(args.background_vertical):
        print(f"Error: Vertical background image not found: {args.background_vertical}")
        sys.exit(1)
        
    # Calculate fallback num_workers
    if args.num_workers is None:
        cpu_count = os.cpu_count() or 4
        # Reserve 2 cores for OS/FFmpeg muxing, minimum 1 worker
        args.num_workers = max(1, cpu_count - 2)
    elif args.num_workers < 1:
        print("Error: --num-workers must be at least 1.")
        sys.exit(1)
        
    # 2. Extract Audio Features (Loaded once and shared between renders)
    print(">>> Stage 1/2: Analyzing Audio (STFT, RMS, & Onset Transients)...")
    try:
        audio_data = analyze_audio(args.audio, fps=FPS)
    except Exception as e:
        print(f"Error analyzing audio: {e}")
        sys.exit(1)
        
    duration = audio_data['duration']
    print(f"Loaded audio: {duration:.2f} seconds ({audio_data['total_frames']} frames @ {FPS} FPS)")

    # 2.5 Optional static preview-only execution (renders a single frame and exits)
    if args.preview_only:
        preview_dir = os.path.dirname(os.path.abspath(args.preview_only))
        if preview_dir:
            os.makedirs(preview_dir, exist_ok=True)
            
        if args.orientation == "horizontal":
            width, height = 1920, 1080
        else:
            width, height = 1080, 1920
            
        prepared_bg = prepare_background(bg_img, width, height)
        target_frame = min(30, audio_data['total_frames'] - 1)
        
        harmonics_history = []
        for i in range(6):
            str_history = []
            for m in range(20):
                k_e = max(0, target_frame - m)
                str_history.append(audio_data['strings_data'][i]['harmonics'][k_e])
            harmonics_history.append(str_history)
            
        onset_val = audio_data['onset_envelope'][target_frame]
        rms_val = audio_data['rms'][target_frame]
        
        dust_system = DustSystem(num_particles=80, width=width, height=height)
        
        task_args = (
            target_frame, width, height, args.orientation, prepared_bg,
            harmonics_history, onset_val, rms_val, args.title, args.subtitle, dust_system,
            args.string_opacity, args.fade_top, args.opacity_top, args.bg_dim, args.vignette_strength,
            args.string_spacing, args.string_offset_x, args.string_offset_y,
            args.fade_left, args.opacity_left, args.fade_right, args.opacity_right, args.string_direction,
            args.fade_in, args.fade_out, audio_data['total_frames']
        )
        
        _, frame = render_single_frame(task_args)
        cv2.imwrite(args.preview_only, frame)
        print(f"Successfully generated preview frame: {args.preview_only}")
        sys.exit(0)
    
    # 3. Trigger Render Pipeline(s)
    print(">>> Stage 2/2: Beginning Parallel Render Pipeline...")
    
    # Select horizontal/vertical configurations
    render_tasks = []
    
    if args.orientation in ["horizontal", "both"]:
        # Output filename format for 'both' option
        if args.orientation == "both":
            base, ext = os.path.splitext(args.output)
            out_path = f"{base}_horizontal{ext}"
        else:
            out_path = args.output
            
        render_tasks.append({
            'orientation': 'horizontal',
            'bg_path': args.background,
            'out_path': out_path
        })
        
    if args.orientation in ["vertical", "both"]:
        if args.orientation == "both":
            base, ext = os.path.splitext(args.output)
            out_path = f"{base}_vertical{ext}"
        else:
            out_path = args.output
            
        # Fallback to main background if background_vertical is not provided
        v_bg = args.background_vertical if args.background_vertical else args.background
        
        render_tasks.append({
            'orientation': 'vertical',
            'bg_path': v_bg,
            'out_path': out_path
        })
        
    # Run the rendering tasks
    all_success = True
    for task in render_tasks:
        success = render_video(
            orientation=task['orientation'],
            audio_path=args.audio,
            bg_path=task['bg_path'],
            output_path=task['out_path'],
            title=args.title,
            subtitle=args.subtitle,
            preview_enabled=args.preview,
            audio_data=audio_data,
            num_workers=args.num_workers,
            gui_enabled=args.gui,
            string_opacity=args.string_opacity,
            fade_top=args.fade_top,
            opacity_top=args.opacity_top,
            bg_dim=args.bg_dim,
            vignette_strength=args.vignette_strength,
            string_spacing=args.string_spacing,
            string_offset_x=args.string_offset_x,
            string_offset_y=args.string_offset_y,
            fade_left=args.fade_left,
            opacity_left=args.opacity_left,
            fade_right=args.fade_right,
            opacity_right=args.opacity_right,
            string_direction=args.string_direction,
            output_audio=args.output_audio,
            fade_in=args.fade_in,
            fade_out=args.fade_out
        )
        if not success:
            all_success = False
            
    if all_success:
        print("\n>>> Pipeline execution completed successfully!")
    else:
        print("\n>>> Pipeline execution completed with errors.")
        sys.exit(1)


if __name__ == "__main__":
    # Multi-processing safety check for Windows spawn start method
    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method('spawn')
    main()
