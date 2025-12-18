"""
Spectrogram generation and visualization for pronunciation analysis.
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Streamlit
from typing import Tuple, Optional
import io
import base64


def generate_mel_spectrogram(y: np.ndarray, sr: int,
                             n_mels: int = 128,
                             n_fft: int = 2048,
                             hop_length: int = 512,
                             fmax: int = 8000) -> np.ndarray:
    """
    Generate mel spectrogram from audio.
    
    Args:
        y: Audio signal
        sr: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length between frames
        fmax: Maximum frequency
        
    Returns:
        Mel spectrogram in dB scale
    """
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft,
        hop_length=hop_length, fmax=fmax
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db


def generate_spectrogram_image(S_db: np.ndarray, sr: int,
                               hop_length: int = 512,
                               title: str = "Mel Spectrogram",
                               output_path: Optional[str] = None,
                               show_axes: bool = True,
                               figsize: Tuple[int, int] = (10, 4)) -> str:
    """
    Generate spectrogram image optimized for LLM vision analysis.
    
    Args:
        S_db: Mel spectrogram in dB
        sr: Sample rate
        hop_length: Hop length used for spectrogram
        title: Title for the plot
        output_path: Path to save image (optional)
        show_axes: Whether to show axes and colorbar
        figsize: Figure size
        
    Returns:
        Path to saved image or base64 encoded string
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    img = librosa.display.specshow(
        S_db, sr=sr, hop_length=hop_length,
        x_axis='time' if show_axes else None,
        y_axis='mel' if show_axes else None,
        ax=ax, cmap='viridis'
    )
    
    if show_axes:
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        ax.set_title(title, fontsize=12)
    else:
        ax.axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        return output_path
    else:
        # Return as base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')


def create_comparison_image(user_spec: np.ndarray, 
                            ref_spec: np.ndarray,
                            sr: int,
                            hop_length: int = 512,
                            output_path: Optional[str] = None,
                            user_title: str = "Your Pronunciation",
                            ref_title: str = "Native Speaker Reference") -> str:
    """
    Create side-by-side spectrogram comparison for LLM analysis.
    
    Args:
        user_spec: User's mel spectrogram
        ref_spec: Reference mel spectrogram
        sr: Sample rate
        hop_length: Hop length
        output_path: Path to save image
        user_title: Title for user spectrogram
        ref_title: Title for reference spectrogram
        
    Returns:
        Path to saved image or base64 string
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Reference (native) spectrogram - TOP
    librosa.display.specshow(
        ref_spec, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis='mel',
        ax=axes[0], cmap='viridis'
    )
    axes[0].set_title(ref_title, fontsize=14, fontweight='bold')
    axes[0].set_xlabel('')
    
    # User spectrogram - BOTTOM
    librosa.display.specshow(
        user_spec, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis='mel',
        ax=axes[1], cmap='viridis'
    )
    axes[1].set_title(user_title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        return output_path
    else:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')


def create_pitch_comparison_plot(user_pitch: dict, 
                                  ref_pitch: dict,
                                  sr: int,
                                  hop_length: int = 512,
                                  output_path: Optional[str] = None) -> str:
    """
    Create pitch contour comparison plot.
    
    Args:
        user_pitch: User pitch data from extract_f0
        ref_pitch: Reference pitch data from extract_f0
        sr: Sample rate
        hop_length: Hop length
        output_path: Path to save image
        
    Returns:
        Path to saved image or base64 string
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Time axis for user
    user_times = librosa.frames_to_time(
        np.arange(len(user_pitch['f0_hz'])),
        sr=sr, hop_length=hop_length
    )
    
    # Time axis for reference
    ref_times = librosa.frames_to_time(
        np.arange(len(ref_pitch['f0_hz'])),
        sr=sr, hop_length=hop_length
    )
    
    # Plot reference pitch
    ref_f0 = ref_pitch['f0_semitones'].copy()
    ref_f0[np.isnan(ref_f0)] = None
    ax.plot(ref_times, ref_f0, 'b-', linewidth=2, 
            label='Native Speaker', alpha=0.8)
    
    # Plot user pitch
    user_f0 = user_pitch['f0_semitones'].copy()
    user_f0[np.isnan(user_f0)] = None
    ax.plot(user_times, user_f0, 'r-', linewidth=2,
            label='Your Pronunciation', alpha=0.8)
    
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Pitch (semitones from mean)', fontsize=12)
    ax.set_title('Pitch Contour Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        return output_path
    else:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')


def extract_pitch_contour(y: np.ndarray, sr: int) -> dict:
    """
    Extract pitch contour for Japanese pitch accent analysis.
    
    Args:
        y: Audio signal
        sr: Sample rate
        
    Returns:
        Dictionary with pitch information
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=50, fmax=500, sr=sr
    )
    
    # Get voiced F0 values
    f0_voiced = f0[~np.isnan(f0)]
    
    # Calculate mean F0
    if len(f0_voiced) > 0:
        mean_f0 = np.nanmean(f0_voiced)
        f0_semitones = 12 * np.log2(f0 / mean_f0)
    else:
        mean_f0 = None
        f0_semitones = np.zeros_like(f0)
    
    return {
        'f0_hz': f0,
        'f0_semitones': f0_semitones,
        'voiced_flag': voiced_flag,
        'mean_f0': mean_f0
    }
