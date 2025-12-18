"""
Dynamic Time Warping alignment and pronunciation scoring.
"""

import numpy as np
import librosa
from typing import Dict, List, Tuple, Optional


def compute_dtw_alignment(user_audio: np.ndarray, 
                          ref_audio: np.ndarray,
                          sr: int,
                          n_mfcc: int = 13) -> Dict:
    """
    Compute DTW alignment between user and reference audio.
    
    Args:
        user_audio: User's audio signal
        ref_audio: Reference audio signal
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        
    Returns:
        Dictionary with alignment results
    """
    # Extract MFCC features
    user_mfcc = librosa.feature.mfcc(y=user_audio, sr=sr, n_mfcc=n_mfcc)
    ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=sr, n_mfcc=n_mfcc)
    
    # Compute DTW
    D, wp = librosa.sequence.dtw(
        X=user_mfcc, Y=ref_mfcc,
        metric='cosine',
        backtrack=True
    )
    
    # Normalized distance (lower = more similar)
    normalized_distance = D[-1, -1] / len(wp)
    
    # Convert to similarity score (0-100)
    # Empirically, good pronunciation has distance < 5
    similarity_score = max(0, min(100, 100 - normalized_distance * 15))
    
    return {
        'cost_matrix': D,
        'warping_path': wp,
        'normalized_distance': normalized_distance,
        'similarity_score': similarity_score,
        'user_mfcc': user_mfcc,
        'ref_mfcc': ref_mfcc
    }


def analyze_mora_timing(user_audio: np.ndarray,
                        ref_audio: np.ndarray, 
                        sr: int,
                        num_morae: int) -> Dict:
    """
    Analyze mora timing differences.
    Japanese morae should be equal duration.
    
    Args:
        user_audio: User's audio signal
        ref_audio: Reference audio signal
        sr: Sample rate
        num_morae: Number of morae in the word
        
    Returns:
        Dictionary with timing analysis
    """
    if num_morae < 2:
        return {
            'timing_ratios': [1.0],
            'timing_variance': 0.0,
            'timing_feedback': "Word has only one mora.",
            'timing_score': 100
        }
    
    alignment = compute_dtw_alignment(user_audio, ref_audio, sr)
    wp = alignment['warping_path']
    
    # Segment warping path into mora regions
    user_len = wp[-1, 0] + 1
    ref_len = wp[-1, 1] + 1
    
    mora_boundaries_user = np.linspace(0, user_len, num_morae + 1)
    mora_boundaries_ref = np.linspace(0, ref_len, num_morae + 1)
    
    timing_ratios = []
    for i in range(num_morae):
        user_duration = mora_boundaries_user[i+1] - mora_boundaries_user[i]
        ref_duration = mora_boundaries_ref[i+1] - mora_boundaries_ref[i]
        ratio = user_duration / ref_duration if ref_duration > 0 else 1.0
        timing_ratios.append(ratio)
    
    timing_variance = np.var(timing_ratios)
    timing_feedback = _get_timing_feedback(timing_ratios)
    
    # Score: lower variance is better
    timing_score = max(0, min(100, 100 - timing_variance * 200))
    
    return {
        'timing_ratios': timing_ratios,
        'timing_variance': timing_variance,
        'timing_feedback': timing_feedback,
        'timing_score': timing_score
    }


def _get_timing_feedback(ratios: List[float]) -> str:
    """Generate human-readable timing feedback."""
    issues = []
    for i, ratio in enumerate(ratios):
        if ratio > 1.4:
            issues.append(f"モーラ {i+1}: 長すぎ ({ratio:.1f}x) - too long")
        elif ratio < 0.6:
            issues.append(f"モーラ {i+1}: 短すぎ ({ratio:.1f}x) - too short")
        elif ratio > 1.2:
            issues.append(f"モーラ {i+1}: やや長め ({ratio:.1f}x) - slightly long")
        elif ratio < 0.8:
            issues.append(f"モーラ {i+1}: やや短め ({ratio:.1f}x) - slightly short")
    
    if not issues:
        return "✓ Excellent mora timing! Each mora has equal duration."
    
    return "Timing issues detected:\n" + "\n".join(issues)


def compare_pitch_accents(user_audio: np.ndarray,
                          ref_audio: np.ndarray,
                          sr: int,
                          expected_pattern: str) -> Dict:
    """
    Compare pitch patterns for Japanese pitch accent.
    
    Args:
        user_audio: User's audio signal
        ref_audio: Reference audio signal
        sr: Sample rate
        expected_pattern: Expected pitch pattern type
        
    Returns:
        Dictionary with pitch comparison results
    """
    user_pitch = _extract_pitch_features(user_audio, sr)
    ref_pitch = _extract_pitch_features(ref_audio, sr)
    
    # Classify user's pattern
    user_pattern = _classify_pitch_pattern(user_pitch['f0_semitones'])
    
    pattern_correct = user_pattern == expected_pattern
    
    # Calculate pitch similarity score
    pitch_score = _calculate_pitch_similarity(user_pitch, ref_pitch)
    
    feedback = _generate_pitch_feedback(user_pattern, expected_pattern, pattern_correct)
    
    return {
        'user_pattern': user_pattern,
        'expected_pattern': expected_pattern,
        'pattern_correct': pattern_correct,
        'user_pitch_contour': user_pitch,
        'ref_pitch_contour': ref_pitch,
        'pitch_score': pitch_score,
        'feedback': feedback
    }


def _extract_pitch_features(y: np.ndarray, sr: int) -> Dict:
    """Extract pitch features for analysis."""
    f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
    
    f0_voiced = f0[~np.isnan(f0)]
    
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


def _classify_pitch_pattern(f0_semitones: np.ndarray) -> str:
    """
    Classify the pitch accent pattern.
    
    Japanese pitch patterns:
    - heiban (平板): flat, no accent drop
    - atamadaka (頭高): high on first mora, drops
    - nakadaka (中高): rises then falls mid-word
    - odaka (尾高): high until final mora, drops on particle
    """
    f0_clean = f0_semitones[~np.isnan(f0_semitones)]
    
    if len(f0_clean) < 3:
        return 'unknown'
    
    # Segment into thirds
    n = len(f0_clean)
    first = np.mean(f0_clean[:n//3])
    middle = np.mean(f0_clean[n//3:2*n//3])
    last = np.mean(f0_clean[2*n//3:])
    
    # Calculate differences
    diff_first_middle = first - middle
    diff_middle_last = middle - last
    
    # Classification logic based on pitch contour shape
    if first > middle + 1.5 and first > last + 1.5:
        return 'atamadaka'  # 頭高: High-low pattern
    elif middle > first + 0.5 and middle > last + 1.0:
        return 'nakadaka'   # 中高: Low-high-low pattern
    elif abs(first - middle) < 1.5 and abs(middle - last) < 1.5:
        return 'heiban'     # 平板: Relatively flat
    elif last > first - 1.0 and middle > first:
        return 'odaka'      # 尾高: Rise pattern (drops on particle)
    else:
        return 'heiban'     # Default to flat


def _calculate_pitch_similarity(user_pitch: Dict, ref_pitch: Dict) -> float:
    """Calculate similarity between pitch contours."""
    user_f0 = user_pitch['f0_semitones']
    ref_f0 = ref_pitch['f0_semitones']
    
    # Remove NaN values and resample to same length
    user_clean = user_f0[~np.isnan(user_f0)]
    ref_clean = ref_f0[~np.isnan(ref_f0)]
    
    if len(user_clean) < 2 or len(ref_clean) < 2:
        return 50.0  # Default middle score
    
    # Resample to same length
    target_len = min(len(user_clean), len(ref_clean), 100)
    user_resampled = np.interp(
        np.linspace(0, 1, target_len),
        np.linspace(0, 1, len(user_clean)),
        user_clean
    )
    ref_resampled = np.interp(
        np.linspace(0, 1, target_len),
        np.linspace(0, 1, len(ref_clean)),
        ref_clean
    )
    
    # Calculate correlation
    correlation = np.corrcoef(user_resampled, ref_resampled)[0, 1]
    
    # Convert to score (0-100)
    if np.isnan(correlation):
        return 50.0
    
    score = max(0, min(100, (correlation + 1) * 50))
    return score


def _generate_pitch_feedback(user_pattern: str, 
                             expected_pattern: str,
                             pattern_correct: bool) -> str:
    """Generate feedback about pitch accent."""
    pattern_names = {
        'heiban': '平板 (flat)',
        'atamadaka': '頭高 (head-high)',
        'nakadaka': '中高 (middle-high)', 
        'odaka': '尾高 (tail-high)',
        'unknown': 'unclear'
    }
    
    user_name = pattern_names.get(user_pattern, user_pattern)
    expected_name = pattern_names.get(expected_pattern, expected_pattern)
    
    if pattern_correct:
        return f"✓ Correct pitch pattern! You produced {user_name} as expected."
    else:
        return (f"Pitch pattern mismatch:\n"
                f"  Expected: {expected_name}\n"
                f"  Detected: {user_name}\n"
                f"  Try adjusting where your pitch rises and falls.")


def calculate_overall_score(dtw_score: float, 
                            timing_score: float,
                            pitch_score: float,
                            weights: Tuple[float, float, float] = (0.4, 0.3, 0.3)) -> float:
    """
    Calculate overall pronunciation score.
    
    Args:
        dtw_score: DTW similarity score (0-100)
        timing_score: Mora timing score (0-100)
        pitch_score: Pitch accent score (0-100)
        weights: Weights for each component
        
    Returns:
        Overall score (0-100)
    """
    return (dtw_score * weights[0] + 
            timing_score * weights[1] + 
            pitch_score * weights[2])
