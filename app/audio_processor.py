"""
Audio processing utilities for recording and preprocessing speech.
"""

import numpy as np
import librosa
import soundfile as sf
import io
from typing import Tuple, Optional


def record_audio(duration: float, sr: int = 22050) -> np.ndarray:
    """
    Record audio from microphone.
    
    Args:
        duration: Recording duration in seconds
        sr: Sample rate
        
    Returns:
        Audio signal as numpy array
    """
    import sounddevice as sd
    
    print(f"Recording for {duration} seconds...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    print("Recording complete.")
    return audio.flatten()


def preprocess_audio(y: np.ndarray, sr: int,
                     normalize: bool = True,
                     trim_silence: bool = True,
                     top_db: int = 30) -> np.ndarray:
    """
    Preprocess audio signal.

    Args:
        y: Audio signal
        sr: Sample rate
        normalize: Whether to normalize amplitude
        trim_silence: Whether to trim leading/trailing silence
        top_db: Threshold in dB for silence trimming (higher = more aggressive)

    Returns:
        Preprocessed audio signal
    """
    if normalize:
        y = librosa.util.normalize(y)

    if trim_silence:
        # Trim silence from beginning and end
        # top_db=30 means anything 30dB below peak is silence (more aggressive)
        y, _ = librosa.effects.trim(y, top_db=top_db)

        # Add a tiny bit of padding (50ms) to avoid cutting off attack
        pad_samples = int(0.05 * sr)
        # Only pad if we have room
        y = np.pad(y, (pad_samples, pad_samples), mode='constant', constant_values=0)

    return y


def load_audio_file(file_path: str, sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Load audio from file.
    
    Args:
        file_path: Path to audio file
        sr: Target sample rate
        
    Returns:
        Tuple of (audio signal, sample rate)
    """
    y, loaded_sr = librosa.load(file_path, sr=sr)
    return y, sr


def load_audio_from_bytes(audio_bytes: bytes, sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Load audio from bytes (for Streamlit file uploader).
    
    Args:
        audio_bytes: Raw audio bytes
        sr: Target sample rate
        
    Returns:
        Tuple of (audio signal, sample rate)
    """
    # Create a file-like object from bytes
    audio_io = io.BytesIO(audio_bytes)
    y, loaded_sr = sf.read(audio_io)
    
    # Resample if needed
    if loaded_sr != sr:
        y = librosa.resample(y, orig_sr=loaded_sr, target_sr=sr)
    
    # Convert to mono if stereo
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    
    return y.astype(np.float32), sr


def extract_f0(y: np.ndarray, sr: int, 
               fmin: float = 50, fmax: float = 500) -> dict:
    """
    Extract fundamental frequency (pitch) contour.
    
    Args:
        y: Audio signal
        sr: Sample rate
        fmin: Minimum frequency for pitch detection
        fmax: Maximum frequency for pitch detection
        
    Returns:
        Dictionary with pitch information
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr
    )
    
    # Get voiced F0 values
    f0_voiced = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]
    
    # Calculate mean F0
    mean_f0 = np.nanmean(f0_voiced) if len(f0_voiced) > 0 else None
    
    # Convert to semitones relative to mean
    if mean_f0 is not None and mean_f0 > 0:
        f0_semitones = 12 * np.log2(f0 / mean_f0)
    else:
        f0_semitones = np.zeros_like(f0)
    
    return {
        'f0_hz': f0,
        'f0_semitones': f0_semitones,
        'voiced_flag': voiced_flag,
        'voiced_probs': voiced_probs,
        'mean_f0': mean_f0
    }


def get_audio_duration(y: np.ndarray, sr: int) -> float:
    """Get duration of audio in seconds."""
    return len(y) / sr


def audio_to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    """
    Convert audio array to WAV bytes for playback.
    
    Args:
        y: Audio signal
        sr: Sample rate
        
    Returns:
        WAV file as bytes
    """
    buffer = io.BytesIO()
    sf.write(buffer, y, sr, format='WAV')
    buffer.seek(0)
    return buffer.read()
