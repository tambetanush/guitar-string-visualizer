import cv2
import numpy as np

class DustSystem:
    """
    Simulates a 3D-like floating dust particle system with parallax offsets.
    Fully stateless and deterministic to allow multiprocessing parallel frame rendering.
    """
    def __init__(self, num_particles=80, width=1920, height=1080):
        self.num_particles = num_particles
        self.width = width
        self.height = height
        
        # Add buffer margins to spawn/wrap particles smoothly off-screen
        self.margin = 100
        
        # Random initial positions
        self.pos_init = np.random.uniform(
            low=[-self.margin, -self.margin],
            high=[width + self.margin, height + self.margin],
            size=(num_particles, 2)
        )
        
        # Slow drift velocities (Y is negative to drift upward)
        self.vel = np.random.uniform(
            low=[-0.3, -1.2],
            high=[0.3, -0.3],
            size=(num_particles, 2)
        )
        
        # Depths: smaller depth (0.1) means far away (slow, small, dim),
        # larger depth (1.2) means close to camera (fast, large, bright)
        self.depth = np.random.uniform(0.15, 1.2, size=num_particles)
        
        # Base sizes scaled by depth
        self.base_size = np.random.uniform(1.0, 3.5, size=num_particles)
        
        # Random phase offset for alpha pulsing
        self.phase = np.random.uniform(0, 2 * np.pi, size=num_particles)
        self.pulse_speed = np.random.uniform(0.02, 0.08, size=num_particles)

        # Sway parameters for wind-drift
        self.sway_amp = np.random.uniform(15.0, 40.0, size=num_particles)
        self.sway_freq = np.random.uniform(0.8, 2.2, size=num_particles)
        self.sway_phase = np.random.uniform(0, 2 * np.pi, size=num_particles)

    def draw(self, frame, frame_idx, cam_dx, cam_dy, onset_val=0.0):
        """
        Renders particles onto a separate canvas, applies a soft blur, and blends it additively.
        Positions are computed deterministically using frame_idx to support parallel renders.
        Integrates horizontal wind sway and transient-driven onset scatter/brightness pulse.
        """
        dust_overlay = np.zeros_like(frame, dtype=np.float32)
        
        # Calculate wrapping span boundaries
        span_x = self.width + 2 * self.margin
        span_y = self.height + 2 * self.margin
        
        # Compute exact positions for the given frame_idx (deterministic wrapping + wind sway)
        t = frame_idx / 30.0  # Time in seconds (assuming 30 FPS)
        sway = self.sway_amp * np.sin(self.sway_freq * t + self.sway_phase)
        
        x_vals = (self.pos_init[:, 0] + self.vel[:, 0] * frame_idx + sway + self.margin) % span_x - self.margin
        y_vals = (self.pos_init[:, 1] + self.vel[:, 1] * frame_idx + self.margin) % span_y - self.margin
        
        for i in range(self.num_particles):
            # Calculate basic drawing position with parallax (depth * camera_offset)
            # Apply onset reaction: jump upward and scatter horizontally relative to depth
            onset_jump_y = -45.0 * onset_val * self.depth[i]
            onset_scatter_x = 25.0 * onset_val * np.sin(self.phase[i] * 3.0) * self.depth[i]
            
            draw_x = x_vals[i] + self.depth[i] * cam_dx + onset_scatter_x
            draw_y = y_vals[i] + self.depth[i] * cam_dy + onset_jump_y
            
            # Skip drawing if outside actual screen boundaries (plus some margin)
            if not (-20 <= draw_x <= self.width + 20 and -20 <= draw_y <= self.height + 20):
                continue
                
            # Compute dynamic size (pulsed by audio onset) and brightness based on depth and alpha pulse
            current_phase = self.phase[i] + self.pulse_speed[i] * frame_idx
            
            # Size increases on onset
            r = max(1.0, self.base_size[i] * (0.5 + 0.5 * self.depth[i]) * (1.0 + 0.65 * onset_val))
            
            # Alpha/brightness increases on onset
            alpha = (0.3 + 0.3 * np.sin(current_phase)) * (0.2 + 0.8 * (self.depth[i] / 1.2))
            alpha = np.clip(alpha + 0.45 * onset_val * (0.5 + 0.5 * self.depth[i]), 0.0, 1.0)
            
            # Determine color: warm, soft amber dust (RGB: 255, 230, 190)
            color = (190 * alpha, 230 * alpha, 255 * alpha)  # BGR format
            
            # Draw anti-aliased solid circle
            cv2.circle(dust_overlay, (int(draw_x), int(draw_y)), int(round(r)), color, -1, lineType=cv2.LINE_AA)
            
        # Apply a mild blur to make particles look soft
        dust_overlay_blurred = cv2.GaussianBlur(dust_overlay, (5, 5), 0)
        
        # Convert to uint8 and blend additively in-place (avoiding float conversion bugs)
        dust_overlay_uint8 = np.clip(dust_overlay_blurred, 0, 255).astype(np.uint8)
        cv2.add(frame, dust_overlay_uint8, dst=frame)


def apply_vignette_and_dim(frame, dim_factor=0.35, vignette_strength=0.85):
    """
    Applies background dimming and a circular vignette effect to a frame.
    """
    h, w = frame.shape[:2]
    
    # Create vignette mask
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    
    # Normalized square distance from center
    rx = (x - cx) / cx
    ry = (y - cy) / cy
    dist_sq = rx**2 + ry**2
    
    # Vignette curve: 1 at center, drops off towards corners
    vignette = 1.0 - vignette_strength * dist_sq
    vignette = np.clip(vignette, 0.0, 1.0)
    
    # Expand dimensions for broadcasting (H, W, 1)
    vignette = np.expand_dims(vignette, axis=2)
    
    # Dim the frame and apply vignette in a single step
    processed = (frame.astype(np.float32) * dim_factor * vignette).astype(np.uint8)
    return processed


def get_camera_drift(frame_idx, fps=30):
    """
    Generates an organic camera drift offset (dx, dy) using multiple low-frequency sine/cosine waves.
    """
    t = frame_idx / fps
    dx = 25.0 * np.sin(0.18 * t) + 10.0 * np.sin(0.43 * t)
    dy = 15.0 * np.cos(0.15 * t) + 6.0 * np.cos(0.35 * t)
    return dx, dy


def crop_and_warp_background(bg_image, target_w, target_h, dx, dy, frame_idx, fps=30):
    """
    Applies affine warp (slow rotation + scaling + translation drift) directly to the background image.
    No pre-zoom crop padding is used, using the base image completely.
    """
    t = frame_idx / float(fps)
    
    # Compute rotation and scale wobble matrices (amplified frequency & amplitude)
    angle = 1.8 * np.sin(0.11 * t)  # slowly rotate +/- 1.8 degrees
    scale = 1.04 + 0.025 * np.cos(0.08 * t)  # slowly breathe 1.015 to 1.065
    
    center = (target_w / 2.0, target_h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    
    # Add translation camera drift (dx, dy) directly to the warp matrix
    M[0, 2] += dx
    M[1, 2] += dy
    
    # Warp the frame with bilinear interpolation and border replication
    wobbled = cv2.warpAffine(bg_image, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    
    return wobbled


def prepare_background(bg_image, target_w, target_h):
    """
    Resizes and crops a background image to exactly (target_w, target_h)
    maintaining the aspect ratio (crop-to-fill).
    """
    img_h, img_w = bg_image.shape[:2]
    scale = max(target_w / img_w, target_h / img_h)
    
    new_w = int(round(img_w * scale))
    new_h = int(round(img_h * scale))
    
    resized = cv2.resize(bg_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Center crop to target requirements
    crop_x = (new_w - target_w) // 2
    crop_y = (new_h - target_h) // 2
    
    return resized[crop_y:crop_y + target_h, crop_x:crop_x + target_w].copy()


def apply_bloom_glow(frame, strings_canvas, rms_val=0.5, string_opacity=1.0, 
                     fade_top=0.0, opacity_top=0.0,
                     fade_left=0.0, opacity_left=0.0,
                     fade_right=0.0, opacity_right=0.0):
    """
    Applies multi-stage Gaussian blur bloom to strings and blends them onto the frame.
    Glow intensity scales dynamically with RMS energy (volume).
    Supports 4-way vertical/horizontal transparency gradients and global string opacity setting.
    
    Args:
        frame: The background frame to draw onto (modified in place)
        strings_canvas: Binary or BGR frame containing only the drawn string lines
        rms_val: Overall audio RMS volume level (0.0 to 1.0)
        string_opacity: Base/maximum opacity of the strings (0.0 to 1.0)
        fade_top: Percentage height from top (0.0 to 1.0) to fade out strings
        opacity_top: Minimum opacity level at the very top (0.0 to 1.0)
        fade_left: Percentage width from left (0.0 to 1.0) to fade out strings
        opacity_left: Minimum opacity level at the absolute left edge (0.0 to 1.0)
        fade_right: Percentage width from right (0.0 to 1.0) to fade out strings
        opacity_right: Minimum opacity level at the absolute right edge (0.0 to 1.0)
    """
    h, w = strings_canvas.shape[:2]
    
    # 1. Create 1D vertical alpha mask (normalized 0.0 to 1.0)
    alpha_y = np.ones(h, dtype=np.float32)
    if fade_top > 0.0:
        fade_boundary_y = int(h * fade_top)
        if fade_boundary_y > 0:
            # Steep curve (power 2.5)
            normalized_ramp_y = np.linspace(0.0, 1.0, fade_boundary_y, dtype=np.float32) ** 2.5
            ramp_y = opacity_top + (1.0 - opacity_top) * normalized_ramp_y
            alpha_y[:fade_boundary_y] = ramp_y
            
    # 2. Create 1D horizontal alpha mask (normalized 0.0 to 1.0)
    alpha_x = np.ones(w, dtype=np.float32)
    
    # Left fade
    if fade_left > 0.0:
        fade_boundary_l = int(w * fade_left)
        if fade_boundary_l > 0:
            normalized_ramp_l = np.linspace(0.0, 1.0, fade_boundary_l, dtype=np.float32) ** 2.5
            ramp_l = opacity_left + (1.0 - opacity_left) * normalized_ramp_l
            alpha_x[:fade_boundary_l] = ramp_l
            
    # Right fade
    if fade_right > 0.0:
        fade_boundary_r = int(w * fade_right)
        if fade_boundary_r > 0:
            normalized_ramp_r = np.linspace(0.0, 1.0, fade_boundary_r, dtype=np.float32) ** 2.5
            ramp_r = opacity_right + (1.0 - opacity_right) * normalized_ramp_r
            # Reverse for right-side fade
            alpha_x[-fade_boundary_r:] = ramp_r[::-1]
            
    # Reshape and multiply both dimensions, then apply global string_opacity
    alpha_mask = (alpha_y.reshape(h, 1, 1) * alpha_x.reshape(1, w, 1)) * string_opacity
    strings_canvas_scaled = (strings_canvas.astype(np.float32) * alpha_mask).astype(np.uint8)

    # Create core glow (tight, high intensity)
    core_blur = cv2.GaussianBlur(strings_canvas_scaled, (9, 9), 0)
    
    # Create wide bloom (broad, low intensity)
    wide_blur = cv2.GaussianBlur(strings_canvas_scaled, (35, 35), 0)
    
    # Scale intensities based on RMS volume (loudness-driven bloom)
    glow_intensity = 0.4 + 1.4 * rms_val
    
    # Combine the sharp strings with the core blur and wide bloom
    glow_overlay = cv2.addWeighted(strings_canvas_scaled, 1.0, core_blur, 1.2 * glow_intensity, 0)
    glow_overlay = cv2.addWeighted(glow_overlay, 1.0, wide_blur, 0.5 * glow_intensity, 0)
    
    # Blend the glow onto the original frame additively in-place
    # cv2.add automatically handles BGR saturation (clamping to 255) for uint8 inputs
    cv2.add(frame, glow_overlay, dst=frame)


def apply_motion_blur(current_frame, prev_frame, mix_factor=0.75):
    """
    Performs temporal blending between the current frame and the previous frame
    to simulate high-fidelity motion blur.
    
    Args:
        current_frame: Freshly rendered frame (uint8 BGR)
        prev_frame: The output frame from the previous timestep (uint8 BGR)
        mix_factor: Weight of current frame (0.0 to 1.0). Higher means less motion blur.
    """
    if prev_frame is None:
        return current_frame.copy()
    
    # Temporal filter: Blend current frame and previous frame
    return cv2.addWeighted(current_frame, mix_factor, prev_frame, 1.0 - mix_factor, 0)
