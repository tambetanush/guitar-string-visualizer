import numpy as np
import librosa
import soundfile as sf
from scipy.signal import lfilter

# Define guitar string fundamental frequencies
GUITAR_STRINGS = {
    'E2': 82.41,
    'A2': 110.00,
    'D3': 146.83,
    'G3': 196.00,
    'B3': 246.94,
    'E4': 329.63
}

def load_audio(audio_path, target_sr=22050):
    """
    Loads an audio file and returns the waveform and its sampling rate.
    Converts stereo to mono by default.
    """
    y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    return y, sr

def get_audio_duration(audio_path):
    """
    Returns the duration of the audio file in seconds.
    """
    with sf.SoundFile(audio_path) as f:
        return len(f) / f.samplerate

def extract_band_energy(D_magnitude, freq, sr, n_fft, bandwidth_hz=12.0):
    """
    Extracts the energy of a specific frequency band from the STFT magnitude matrix.
    Summing magnitudes in bins within [freq - bandwidth_hz/2, freq + bandwidth_hz/2].
    """
    df = sr / n_fft
    center_bin = int(round(freq / df))
    
    # Calculate how many bins we need to cover the bandwidth
    half_width_bins = max(1, int(round((bandwidth_hz / 2.0) / df)))
    
    start_bin = max(0, center_bin - half_width_bins)
    end_bin = min(D_magnitude.shape[0] - 1, center_bin + half_width_bins)
    
    # Sum the STFT magnitude over the frequency bins for each time frame
    band_energy = np.sum(D_magnitude[start_bin:end_bin + 1, :], axis=0)
    return band_energy

def smooth_signal(data, alpha=0.15):
    """
    Applies exponential smoothing to the 1D signal using scipy's lfilter.
    Formula: y[t] = alpha * x[t] + (1 - alpha) * y[t-1]
    """
    if len(data) == 0:
        return data
    # lfilter rational transfer function parameters:
    # b = [alpha], a = [1, -(1 - alpha)]
    # This matches the difference equation exactly.
    b = [alpha]
    a = [1.0, -(1.0 - alpha)]
    return lfilter(b, a, data)

def normalize_amplitudes(amplitudes, percentile=99.5):
    """
    Normalizes the amplitude track by scaling to a high percentile.
    """
    if len(amplitudes) == 0:
        return amplitudes
    
    max_val = np.percentile(amplitudes, percentile)
    if max_val > 1e-6:
        normalized = np.clip(amplitudes / max_val, 0.0, 1.0)
    else:
        normalized = np.zeros_like(amplitudes)
    return normalized

def analyze_audio(audio_path, fps=30, alpha=0.12, target_sr=22050, n_fft=4096, hop_length=512):
    """
    Performs full audio analysis for the 6 guitar strings and their harmonics.
    
    Returns:
        dict: A dictionary containing:
            - 'duration': Duration of audio in seconds
            - 'total_frames': Target number of video frames
            - 'rms': Interpolated smoothed RMS energy (1D array)
            - 'strings_data': List of dictionaries per string, each having:
                - 'name': String key (e.g. 'E2')
                - 'fundamental_freq': Hz
                - 'harmonics': Shape (total_frames, 3) for the 3 harmonics
    """
    # 1. Load waveform
    y, sr = load_audio(audio_path, target_sr=target_sr)
    duration = len(y) / sr
    total_frames = int(round(duration * fps))
    
    # 2. Compute STFT and RMS energy
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    D_mag = np.abs(D)
    
    # Compute RMS energy per STFT frame
    rms_raw = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    
    # Compute onset strength envelope for transient/onset detection
    onset_raw = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    
    # STFT and RMS timestamps
    stft_times = librosa.frames_to_time(np.arange(D_mag.shape[1]), sr=sr, hop_length=hop_length)
    # Target video timestamps
    video_times = np.arange(total_frames) / fps
    
    # 3. Analyze each guitar string
    strings_data = []
    
    for string_name, fund_freq in GUITAR_STRINGS.items():
        # We extract energy for the first 3 harmonics: fund_freq, 2 * fund_freq, 3 * fund_freq
        harmonics_data_interpolated = []
        
        for h_idx in [1, 2, 3]:
            target_freq = fund_freq * h_idx
            
            # Extract energy for this specific frequency band
            # For higher harmonics, we slightly widen the bandwidth to account for frequency deviations
            bandwidth = 12.0 * h_idx
            raw_energy = extract_band_energy(D_mag, target_freq, sr, n_fft, bandwidth_hz=bandwidth)
            
            # Smooth the signal
            smoothed_energy = smooth_signal(raw_energy, alpha=alpha)
            
            # Interpolate to 30 FPS video frames
            interpolated_energy = np.interp(video_times, stft_times, smoothed_energy)
            
            # Normalize individually
            normalized_energy = normalize_amplitudes(interpolated_energy)
            harmonics_data_interpolated.append(normalized_energy)
            
        # Shape: (total_frames, 3)
        harmonics_matrix = np.column_stack(harmonics_data_interpolated)
        
        strings_data.append({
            'name': string_name,
            'fundamental_freq': fund_freq,
            'harmonics': harmonics_matrix
        })
        
    # Interpolate and smooth overall RMS energy (for global reactions like camera bounce/vignette scale)
    rms_smoothed = smooth_signal(rms_raw, alpha=0.1)
    rms_interpolated = np.interp(video_times, stft_times, rms_smoothed)
    rms_normalized = normalize_amplitudes(rms_interpolated)
    
    # Interpolate and smooth onset strength envelope (higher alpha for faster transient decay response)
    onset_smoothed = smooth_signal(onset_raw, alpha=0.22)
    onset_interpolated = np.interp(video_times, stft_times, onset_smoothed)
    # Scale to 98th percentile to ensure it's punchy but bounded
    onset_normalized = normalize_amplitudes(onset_interpolated, percentile=98.0)
    
    return {
        'duration': duration,
        'total_frames': total_frames,
        'rms': rms_normalized,
        'onset_envelope': onset_normalized,
        'strings_data': strings_data
    }
