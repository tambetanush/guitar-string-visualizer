import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# String colors in BGR (since OpenCV uses BGR)
# Professional warm-to-cool metal gradient palette (bronze, brass, nickel, platinum)
STRING_STYLES = [
    {'name': 'E2', 'color': (35, 75, 150),   'thickness': 5},  # Warm Copper (RGB: 150, 75, 35)
    {'name': 'A2', 'color': (45, 115, 190),  'thickness': 4},  # Muted Bronze (RGB: 190, 115, 45)
    {'name': 'D3', 'color': (60, 155, 225),  'thickness': 3},  # Warm Brass (RGB: 225, 155, 60)
    {'name': 'G3', 'color': (100, 190, 245), 'thickness': 2},  # Champagne Gold (RGB: 245, 190, 100)
    {'name': 'B3', 'color': (180, 215, 235), 'thickness': 2},  # Soft Nickel/Silver (RGB: 235, 215, 180)
    {'name': 'E4', 'color': (230, 240, 245), 'thickness': 1}   # Bright Platinum/Silver (RGB: 245, 240, 230)
]

# Visual oscillation frequencies for organic, asynchronous movement (Hz)
VISUAL_FREQS = [3.2, 3.7, 4.2, 4.7, 5.2, 5.7]

# Phase offsets for the 3 harmonics to make the waves look complex and organic
PHASE_OFFSETS = [
    [0.0, 1.2, 2.4],  # String 0
    [0.5, 1.7, 2.9],  # String 1
    [1.0, 2.2, 0.4],  # String 2
    [1.5, 2.7, 0.9],  # String 3
    [2.0, 0.2, 1.4],  # String 4
    [2.5, 0.7, 1.9]   # String 5
]

def load_system_font(font_names, size):
    """
    Attempts to load a true-type font from standard system paths.
    Falls back to the default Pillow font if none are found.
    """
    windows_font_dir = os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')
    common_dirs = [
        windows_font_dir,
        '/usr/share/fonts/truetype',
        '/usr/share/fonts',
        '/Library/Fonts',
        '/System/Library/Fonts',
        '.'  # Current directory
    ]
    
    for name in font_names:
        # Check if the name is an absolute path that exists
        if os.path.exists(name):
            try:
                return ImageFont.truetype(name, size)
            except Exception:
                pass
                
        # Look in common directories
        for d in common_dirs:
            if os.path.exists(d):
                for root, dirs, files in os.walk(d):
                    for f in files:
                        if f.lower() == name.lower():
                            try:
                                return ImageFont.truetype(os.path.join(root, f), size)
                            except Exception:
                                pass
                                
    # Fallback
    return ImageFont.load_default()


def calculate_standing_wave(x, L, t, string_idx, harmonics_amplitudes, scale_factor=1.0):
    """
    Computes the displacement y along the string at position x at time t.
    Uses standing-wave physics with 3 harmonic modes.
    
    Args:
        x: 1D numpy array of positions along the string.
        L: Length of the string on-screen.
        t: Time in seconds.
        string_idx: Index of the string (0 to 5).
        harmonics_amplitudes: List/array of shape (3,) with fundamental, 2nd, and 3rd harmonic amplitudes.
        scale_factor: Global visual scale multiplier.
    """
    f_v = VISUAL_FREQS[string_idx]
    phases = PHASE_OFFSETS[string_idx]
    
    # Maximum physical amplitudes in pixels for the modes
    max_amp_m1 = 20.0 * scale_factor
    max_amp_m2 = 11.0 * scale_factor
    max_amp_m3 = 6.0 * scale_factor
    
    # Harmonic amplitudes from audio
    a1, a2, a3 = harmonics_amplitudes
    
    # Standing wave formula components
    # y = A * sin(m * pi * x / L) * sin(2 * pi * f_m * t + phase)
    y1 = a1 * max_amp_m1 * np.sin(1 * np.pi * x / L) * np.sin(2 * np.pi * f_v * t + phases[0])
    y2 = a2 * max_amp_m2 * np.sin(2 * np.pi * x / L) * np.sin(4 * np.pi * f_v * t + phases[1])
    y3 = a3 * max_amp_m3 * np.sin(3 * np.pi * x / L) * np.sin(6 * np.pi * f_v * t + phases[2])
    
    return y1 + y2 + y3


def render_strings(width, height, t, strings_harmonics_at_t, orientation='horizontal', cam_dx=0.0, cam_dy=0.0, onset_val=0.0,
                   string_spacing=1.0, string_offset_x=0.0, string_offset_y=0.0, harmonics_history=None):
    """
    Simulates and renders the six vibrating strings on a black canvas.
    Supports layout spacing scale and horizontal/vertical position offsets.
    Also renders dynamic spectral gradients and vibration-reactive sparkle trails.
    
    Returns:
        numpy.ndarray: uint8 BGR image containing only the glowing strings.
    """
    # Create black canvas for strings
    strings_canvas = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Spacing and layout parameters (scaled by string_spacing)
    active_range_pct = (0.70 if orientation == 'horizontal' else 0.58) * string_spacing
    num_strings = len(STRING_STYLES)
    
    # Transient boost factor (spikes vibration amplitude on beats)
    vibe_scale = 1.0 + 1.8 * onset_val
    
    if orientation == 'horizontal':
        # Strings run left-to-right (from x=0 to x=width)
        L = width
        x_coords = np.linspace(0, L, 150)
        
        # Determine resting y positions (with string_offset_y translation)
        span = height * active_range_pct
        start_y = (height - span) / 2.0 + string_offset_y
        step_y = span / (num_strings - 1)
        
        for i in range(num_strings):
            style = STRING_STYLES[i]
            y_rest = start_y + i * step_y
            
            # Apply parallax translation and string_offset_y
            y_rest_offset = y_rest + 0.5 * cam_dy
            x_start_offset = 0.5 * cam_dx + string_offset_x
            
            # Compute displacement along string with transient scaling
            harmonics = strings_harmonics_at_t[i]
            y_disp = calculate_standing_wave(x_coords, L, t, i, harmonics, scale_factor=vibe_scale)
            
            # Form coordinates array for cv2.polylines
            pts_x = x_coords + x_start_offset
            pts_y = y_rest_offset + y_disp
            
            pts = np.column_stack((pts_x, pts_y)).astype(np.int32)
            
            # Draw gradient string segment by segment
            num_pts = len(pts)
            for j in range(num_pts - 1):
                pt1 = tuple(pts[j])
                pt2 = tuple(pts[j + 1])
                
                # Normalized coordinate along string
                s = j / float(num_pts - 2)
                
                # Compute dynamic morph factor based on high strings' vibration relative to all
                high_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in [3, 4, 5])
                all_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in range(6))
                pitch_factor = high_vibe / (all_vibe + 1e-5)
                morph_factor = np.clip(0.6 * pitch_factor + 0.4 * onset_val, 0.0, 1.0)
                
                # Cool Neon Gradient (BGR): Deep Purple (90, 0, 150) to Aqua Blue (255, 229, 0)
                cool_start = np.array([90, 0, 150])
                cool_end = np.array([255, 229, 0])
                cool_color = (1.0 - s) * cool_start + s * cool_end
                
                # Energetic Gradient (BGR): Hot Magenta (255, 0, 180) to Bright Orange (0, 100, 255)
                energy_start = np.array([255, 0, 180])
                energy_end = np.array([0, 100, 255])
                energy_color = (1.0 - s) * energy_start + s * energy_end
                
                # Blend
                final_color_arr = (1.0 - morph_factor) * cool_color + morph_factor * energy_color
                final_color = tuple(map(int, np.clip(final_color_arr, 0, 255)))
                
                cv2.line(strings_canvas, pt1, pt2, color=final_color, thickness=style['thickness'], lineType=cv2.LINE_AA)
            
    else:
        # Strings run top-to-bottom (from y=0 to y=height)
        L = height
        y_coords = np.linspace(0, L, 150)
        
        # Determine resting x positions (with string_offset_x translation)
        span = width * active_range_pct
        start_x = (width - span) / 2.0 + string_offset_x
        step_x = span / (num_strings - 1)
        
        for i in range(num_strings):
            style = STRING_STYLES[i]
            x_rest = start_x + i * step_x
            
            # Apply parallax translation and string_offset_x
            x_rest_offset = x_rest + 0.5 * cam_dx
            y_start_offset = 0.5 * cam_dy + string_offset_y
            
            # Compute displacement along string with transient scaling
            harmonics = strings_harmonics_at_t[i]
            x_disp = calculate_standing_wave(y_coords, L, t, i, harmonics, scale_factor=vibe_scale)
            
            # Form coordinates array
            pts_x = x_rest_offset + x_disp
            pts_y = y_coords + y_start_offset
            
            pts = np.column_stack((pts_x, pts_y)).astype(np.int32)
            
            # Draw gradient string segment by segment
            num_pts = len(pts)
            for j in range(num_pts - 1):
                pt1 = tuple(pts[j])
                pt2 = tuple(pts[j + 1])
                
                # Normalized coordinate along string
                s = j / float(num_pts - 2)
                
                # Compute dynamic morph factor based on high strings' vibration relative to all
                high_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in [3, 4, 5])
                all_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in range(6))
                pitch_factor = high_vibe / (all_vibe + 1e-5)
                morph_factor = np.clip(0.6 * pitch_factor + 0.4 * onset_val, 0.0, 1.0)
                
                # Cool Neon Gradient (BGR): Deep Purple (90, 0, 150) to Aqua Blue (255, 229, 0)
                cool_start = np.array([90, 0, 150])
                cool_end = np.array([255, 229, 0])
                cool_color = (1.0 - s) * cool_start + s * cool_end
                
                # Energetic Gradient (BGR): Hot Magenta (255, 0, 180) to Bright Orange (0, 100, 255)
                energy_start = np.array([255, 0, 180])
                energy_end = np.array([0, 100, 255])
                energy_color = (1.0 - s) * energy_start + s * energy_end
                
                # Blend
                final_color_arr = (1.0 - morph_factor) * cool_color + morph_factor * energy_color
                final_color = tuple(map(int, np.clip(final_color_arr, 0, 255)))
                
                cv2.line(strings_canvas, pt1, pt2, color=final_color, thickness=style['thickness'], lineType=cv2.LINE_AA)
                
    # D. Render vibration-reactive sparkle trails (if harmonics_history is provided)
    if harmonics_history is not None:
        for i in range(num_strings):
            style = STRING_STYLES[i]
            # Determine resting positions
            if orientation == 'horizontal':
                span = height * active_range_pct
                start_y = (height - span) / 2.0 + string_offset_y
                step_y = span / (num_strings - 1)
                y_rest = start_y + i * step_y
                y_rest_offset = y_rest + 0.5 * cam_dy
                x_start_offset = 0.5 * cam_dx + string_offset_x
                L = width
            else:
                span = width * active_range_pct
                start_x = (width - span) / 2.0 + string_offset_x
                step_x = span / (num_strings - 1)
                x_rest = start_x + i * step_x
                x_rest_offset = x_rest + 0.5 * cam_dx
                y_start_offset = 0.5 * cam_dy + string_offset_y
                L = height
                
            for m in range(1, 20): # past 19 frames
                # Get harmonics at past frame k - m
                harmonics_e = harmonics_history[i][m]
                # Calculate energy
                energy_e = np.sqrt(np.mean(np.square(harmonics_e)))
                
                # Emit sparkles if string was vibrating strongly
                if energy_e > 0.10:
                    # Deterministic random generator for this frame, string, and offset
                    seed = int((t - m/30.0) * 1000 + i * 100) & 0xffffffff
                    rng = np.random.RandomState(seed)
                    
                    # Number of sparkles depending on energy
                    num_sparkles = rng.randint(1, 3) if energy_e > 0.25 else 1
                    
                    for p in range(num_sparkles):
                        # Normalized position along the string where sparkle is emitted
                        s_p = rng.uniform(0.1, 0.9)
                        
                        # Displaced position of the string at time t_e = t - m/30.0
                        t_e = t - m/30.0
                        
                        if orientation == 'horizontal':
                            x_coords_p = np.array([s_p * L])
                            y_disp_init = calculate_standing_wave(x_coords_p, L, t_e, i, harmonics_e, scale_factor=1.0 + 1.8 * energy_e)[0]
                            
                            # Sparkle drifts upwards (negative y) and sways horizontally
                            vel_y = -rng.uniform(1.0, 3.5) # pixels per frame
                            vel_x = rng.uniform(-1.0, 1.0) # pixels per frame
                            
                            # Draw position at current frame
                            draw_x = x_start_offset + s_p * L + vel_x * m
                            draw_y = y_rest_offset + y_disp_init + vel_y * m
                        else:
                            y_coords_p = np.array([s_p * L])
                            x_disp_init = calculate_standing_wave(y_coords_p, L, t_e, i, harmonics_e, scale_factor=1.0 + 1.8 * energy_e)[0]
                            
                            # Sparkle drifts horizontally (sideways) and sways vertically
                            vel_x = rng.uniform(-3.5, 3.5) # pixels per frame
                            vel_y = rng.uniform(-1.0, 1.0) # pixels per frame
                            
                            # Draw position at current frame
                            draw_x = x_rest_offset + x_disp_init + vel_x * m
                            draw_y = y_start_offset + s_p * L + vel_y * m
                            
                        # Decay factor based on age m
                        decay = 1.0 - (m / 20.0)
                        if decay <= 0.0:
                            continue
                            
                        # Sparkle properties
                        r = max(1.0, rng.uniform(1.2, 3.5) * decay)
                        alpha = energy_e * decay
                        
                        # Compute base color matching the string's gradient color at s_p
                        cool_start = np.array([90, 0, 150]) # BGR
                        cool_end = np.array([255, 229, 0])  # BGR
                        cool_color = (1.0 - s_p) * cool_start + s_p * cool_end
                        
                        energy_start = np.array([255, 0, 180]) # BGR
                        energy_end = np.array([0, 100, 255])   # BGR
                        energy_color = (1.0 - s_p) * energy_start + s_p * energy_end
                        
                        high_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in [3, 4, 5])
                        all_vibe = sum(np.mean(np.square(strings_harmonics_at_t[idx])) for idx in range(6))
                        pitch_factor = high_vibe / (all_vibe + 1e-5)
                        morph_factor = np.clip(0.6 * pitch_factor + 0.4 * onset_val, 0.0, 1.0)
                        
                        color_base = (1.0 - morph_factor) * cool_color + morph_factor * energy_color
                        
                        # Add a bright hot white-hot core
                        color_glow = (0.4 * color_base + 0.6 * np.array([255, 255, 255])) * alpha
                        color_glow = tuple(map(int, np.clip(color_glow, 0, 255)))
                        
                        # Draw sparkle circle
                        cv2.circle(strings_canvas, (int(draw_x), int(draw_y)), int(round(r)), color_glow, -1, lineType=cv2.LINE_AA)
                        
    return strings_canvas


def render_text_overlay(frame, title, subtitle, orientation='horizontal'):
    """
    Renders title and subtitle centered on the frame using Pillow for modern typography.
    Adds a soft drop shadow for readability.
    """
    if not title and not subtitle:
        return frame
        
    h, w = frame.shape[:2]
    
    # Convert OpenCV BGR image to PIL RGB Image
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # Select typography font sizes
    title_size = int(h * 0.045) if orientation == 'horizontal' else int(h * 0.035)
    subtitle_size = int(h * 0.022) if orientation == 'horizontal' else int(h * 0.018)
    
    # Load fonts (modern, bold, professional, and interesting system fonts prioritized)
    bold_fonts = [
        'bahnschrift.ttf',       # Windows DIN-style geometric (extremely modern and punchy)
        'gothicb.ttf',           # Century Gothic Bold (clean, geometric Futura-like)
        'seguibl.ttf',           # Segoe UI Black (ultra-heavy weight sans-serif)
        'georgiab.ttf',          # Georgia Bold (premium, elegant serif)
        'framd.ttf',             # Franklin Gothic Demi (strong, editorial sans-serif)
        'segoeuib.ttf',          # Segoe UI Bold
        'arialbd.ttf'
    ]
    reg_fonts = [
        'gothic.ttf',            # Century Gothic Regular
        'corbel.ttf',            # Corbel (elegant humanist sans-serif)
        'segoeui.ttf',           # Segoe UI
        'georgia.ttf',           # Georgia Regular (classic serif subtitle match)
        'arial.ttf'
    ]
    
    title_font = load_system_font(bold_fonts, title_size)
    subtitle_font = load_system_font(reg_fonts, subtitle_size)
    
    # Define layout coordinates based on orientation
    if orientation == 'horizontal':
        # Place title and subtitle at the top
        title_y = int(h * 0.09)
        subtitle_y = int(h * 0.155)
    else:
        # Place Title in the middle and Subtitle/Lyrics near the bottom for YouTube Shorts
        title_y = int(h * 0.48)
        subtitle_y = int(h * 0.82)
        
    # Helper to draw centered text with a shadow
    def draw_centered_text_with_shadow(text, y_pos, font, text_color=(255, 255, 255), shadow_color=(0, 0, 0, 150)):
        # Calculate bounding box
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        x_pos = (w - text_w) // 2
        
        # Draw shadow
        for sx, sy in [(-2, 2), (-1, 1), (1, 1), (2, 2)]:
            draw.text((x_pos + sx, y_pos + sy), text, font=font, fill=shadow_color)
            
        # Draw main text
        draw.text((x_pos, y_pos), text, font=font, fill=text_color)
        
    # Render title
    if title:
        draw_centered_text_with_shadow(title, title_y, title_font, text_color=(255, 255, 255))
        
    # Render subtitle
    if subtitle:
        # Soft amber color for the subtitle to look cinematic (RGB: 255, 190, 110)
        draw_centered_text_with_shadow(subtitle, subtitle_y, subtitle_font, text_color=(255, 190, 110))
        
    # Convert PIL Image back to OpenCV BGR
    frame_out = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return frame_out
