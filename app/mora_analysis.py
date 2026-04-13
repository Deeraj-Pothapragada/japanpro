"""
Mora-level analysis for Japanese pronunciation.

Japanese is a mora-timed language. This module handles:
- Text segmentation into morae
- Kanji to reading conversion using MeCab
- Audio segmentation aligned to morae
- Mora-level pitch comparison
"""

import numpy as np
import re
from typing import List, Tuple, Dict, Optional
import librosa

# Try to import fugashi for MeCab support
try:
    import fugashi
    MECAB_AVAILABLE = True
except ImportError:
    MECAB_AVAILABLE = False
    print("[mora_analysis] fugashi not installed - kanji readings will be estimated")


# Hiragana to mora mapping
# Small kana (ゃ, ゅ, ょ, etc.) combine with previous consonant
SMALL_KANA = set('ぁぃぅぇぉゃゅょゎっんー')
SMALL_KATAKANA = set('ァィゥェォャュョヮッンー')

# Long vowel marker
LONG_VOWEL = 'ー'

# Katakana to Hiragana mapping
KATAKANA_TO_HIRAGANA = {
    chr(k): chr(k - 96) for k in range(0x30A1, 0x30F7)
}


def to_hiragana(text: str) -> str:
    """Convert katakana to hiragana."""
    result = []
    for char in text:
        if char in KATAKANA_TO_HIRAGANA:
            result.append(KATAKANA_TO_HIRAGANA[char])
        else:
            result.append(char)
    return ''.join(result)


def is_hiragana(char: str) -> bool:
    """Check if character is hiragana."""
    return '\u3040' <= char <= '\u309F'


def is_katakana(char: str) -> bool:
    """Check if character is katakana."""
    return '\u30A0' <= char <= '\u30FF'


def is_kanji(char: str) -> bool:
    """Check if character is kanji."""
    return '\u4E00' <= char <= '\u9FFF' or '\u3400' <= char <= '\u4DBF'


# Global MeCab tagger (lazy initialization)
_tagger = None


def get_tagger():
    """Get or create MeCab tagger."""
    global _tagger
    if _tagger is None and MECAB_AVAILABLE:
        try:
            _tagger = fugashi.Tagger()
        except Exception as e:
            print(f"[mora_analysis] Failed to initialize MeCab: {e}")
    return _tagger


def convert_to_reading(text: str) -> str:
    """
    Convert Japanese text (with kanji) to hiragana reading using MeCab.

    Args:
        text: Japanese text possibly containing kanji

    Returns:
        Text with kanji replaced by hiragana readings

    Examples:
        "私は日本人です" -> "わたしはにほんじんです"
        "東京" -> "とうきょう"
    """
    tagger = get_tagger()

    if tagger is None:
        # Fallback: return original text (kanji will be estimated later)
        return text

    try:
        result = []
        for word in tagger(text):
            # Try to get the reading (kana field)
            if word.feature.kana:
                # Convert katakana reading to hiragana
                reading = to_hiragana(word.feature.kana)
                result.append(reading)
            elif word.surface:
                # No reading available, use surface form
                result.append(word.surface)

        return ''.join(result)

    except Exception as e:
        print(f"[mora_analysis] MeCab parsing error: {e}")
        return text


def text_to_morae_with_reading(text: str) -> Tuple[List[str], str]:
    """
    Convert text to morae, using MeCab for accurate kanji readings.

    Args:
        text: Japanese text

    Returns:
        Tuple of (list of morae, full reading string)

    Examples:
        "私は日本人です。" -> (["わ", "た", "し", "は", "に", "ほ", "ん", "じ", "ん", "で", "す"], "わたしはにほんじんです")
    """
    # Get reading
    reading = convert_to_reading(text)

    # Segment into morae
    morae = segment_into_morae(reading)

    return morae, reading


def segment_into_morae(text: str) -> List[str]:
    """
    Segment Japanese text into morae.

    Rules:
    - Each kana is typically one mora
    - Small kana (ゃゅょ) combine with previous kana
    - っ (small tsu) is its own mora
    - ん is its own mora
    - ー (long vowel) is its own mora
    - Kanji are kept as-is (each kanji = 1+ morae, but we can't know without reading)

    Examples:
        "きょう" -> ["きょ", "う"]
        "がっこう" -> ["が", "っ", "こ", "う"]
        "にほんご" -> ["に", "ほ", "ん", "ご"]
        "コーヒー" -> ["こ", "ー", "ひ", "ー"]
        "私は" -> ["私", "は"]  (kanji kept as single unit)
    """
    # Convert katakana to hiragana
    text = to_hiragana(text)

    # Remove punctuation and spaces, but keep kanji
    text = re.sub(r'[。、！？「」『』（）\s\.\,\!\?]', '', text)

    if not text:
        return []

    morae = []
    i = 0

    while i < len(text):
        char = text[i]

        # Check if it's a Japanese character we care about
        if is_hiragana(char) or is_katakana(char) or char == 'ー':
            # Check if next character is a small combining kana (ゃゅょ etc.)
            if i + 1 < len(text) and text[i + 1] in 'ゃゅょぁぃぅぇぉ':
                # Combine with small kana
                morae.append(char + text[i + 1])
                i += 2
            else:
                morae.append(char)
                i += 1
        elif is_kanji(char):
            # Keep kanji as single unit - we don't know its reading
            morae.append(char)
            i += 1
        else:
            # Skip other characters
            i += 1

    return morae


def estimate_kanji_morae(text: str) -> int:
    """
    Estimate the number of morae in text, accounting for kanji.

    This is a rough estimate - assumes each kanji is ~2 morae on average.
    For accurate results, use a reading converter.
    """
    morae = segment_into_morae(text)
    count = 0
    for mora in morae:
        if is_kanji(mora):
            count += 2  # Rough estimate: most kanji are 2 morae
        else:
            count += 1
    return count


def estimate_mora_boundaries(
    audio: np.ndarray,
    sr: int,
    num_morae: int,
    method: str = 'energy'
) -> List[Tuple[float, float]]:
    """
    Estimate mora boundaries in audio.

    Args:
        audio: Audio signal
        sr: Sample rate
        num_morae: Expected number of morae
        method: 'energy' for energy-based, 'uniform' for equal division

    Returns:
        List of (start_time, end_time) tuples for each mora
    """
    duration = len(audio) / sr

    if method == 'uniform':
        # Simple equal division
        mora_duration = duration / num_morae
        boundaries = [
            (i * mora_duration, (i + 1) * mora_duration)
            for i in range(num_morae)
        ]
        return boundaries

    elif method == 'energy':
        # Energy-based segmentation
        # Compute frame energy
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.010 * sr)    # 10ms hop

        # Compute RMS energy
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

        # Find speech regions (above threshold)
        threshold = np.percentile(rms, 20)  # Bottom 20% is silence
        speech_frames = rms > threshold

        # Find start and end of speech
        speech_indices = np.where(speech_frames)[0]
        if len(speech_indices) == 0:
            # Fallback to uniform
            return estimate_mora_boundaries(audio, sr, num_morae, method='uniform')

        start_frame = speech_indices[0]
        end_frame = speech_indices[-1]

        # Convert to time
        start_time = start_frame * hop_length / sr
        end_time = (end_frame + 1) * hop_length / sr

        # Divide speech region into morae
        speech_duration = end_time - start_time
        mora_duration = speech_duration / num_morae

        boundaries = [
            (start_time + i * mora_duration, start_time + (i + 1) * mora_duration)
            for i in range(num_morae)
        ]
        return boundaries

    else:
        raise ValueError(f"Unknown method: {method}")


def extract_pitch_per_mora(
    audio: np.ndarray,
    sr: int,
    mora_boundaries: List[Tuple[float, float]],
    fmin: float = 50,
    fmax: float = 500
) -> List[Dict]:
    """
    Extract pitch information for each mora.

    Args:
        audio: Audio signal
        sr: Sample rate
        mora_boundaries: List of (start_time, end_time) for each mora
        fmin: Minimum frequency for pitch detection
        fmax: Maximum frequency for pitch detection

    Returns:
        List of dicts with pitch info per mora:
        {
            'start': float,
            'end': float,
            'mean_f0': float or None,
            'median_f0': float or None,
            'f0_contour': np.ndarray,
            'pitch_level': 'H' or 'L' or None
        }
    """
    # Extract pitch for entire audio
    hop_length = int(0.010 * sr)  # 10ms
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        hop_length=hop_length
    )

    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    mora_pitch_info = []

    for start, end in mora_boundaries:
        # Get frames within this mora
        mask = (times >= start) & (times < end)
        mora_f0 = f0[mask]

        # Filter out NaN (unvoiced)
        voiced_f0 = mora_f0[~np.isnan(mora_f0)]

        if len(voiced_f0) > 0:
            mean_f0 = np.mean(voiced_f0)
            median_f0 = np.median(voiced_f0)
        else:
            mean_f0 = None
            median_f0 = None

        mora_pitch_info.append({
            'start': start,
            'end': end,
            'mean_f0': mean_f0,
            'median_f0': median_f0,
            'f0_contour': mora_f0,
        })

    # Determine relative pitch levels (H/L)
    # Use median of all mora pitches as reference
    all_pitches = [m['median_f0'] for m in mora_pitch_info if m['median_f0'] is not None]

    if all_pitches:
        median_pitch = np.median(all_pitches)

        for mora in mora_pitch_info:
            if mora['median_f0'] is not None:
                # High if above median, Low if below
                mora['pitch_level'] = 'H' if mora['median_f0'] >= median_pitch else 'L'
            else:
                mora['pitch_level'] = None
    else:
        for mora in mora_pitch_info:
            mora['pitch_level'] = None

    return mora_pitch_info


def compare_mora_pitch(
    user_mora_pitch: List[Dict],
    ref_mora_pitch: List[Dict]
) -> Dict:
    """
    Compare pitch patterns between user and reference at mora level.

    Returns:
        Dict with comparison results:
        {
            'mora_scores': List[float],  # Score per mora (0-100)
            'pattern_match': bool,        # Do H/L patterns match?
            'user_pattern': str,          # e.g., "LHLL"
            'ref_pattern': str,           # e.g., "LHLL"
            'problem_morae': List[int],   # Indices of morae with issues
            'overall_score': float        # Overall mora-level score
        }
    """
    # Handle different lengths
    min_len = min(len(user_mora_pitch), len(ref_mora_pitch))

    if min_len == 0:
        return {
            'mora_scores': [],
            'pattern_match': False,
            'user_pattern': '',
            'ref_pattern': '',
            'problem_morae': [],
            'overall_score': 50.0
        }

    mora_scores = []
    problem_morae = []
    user_pattern = []
    ref_pattern = []

    for i in range(min_len):
        user_mora = user_mora_pitch[i]
        ref_mora = ref_mora_pitch[i]

        user_level = user_mora.get('pitch_level')
        ref_level = ref_mora.get('pitch_level')

        user_pattern.append(user_level or '?')
        ref_pattern.append(ref_level or '?')

        # Score based on pattern match and pitch similarity
        if user_level is None or ref_level is None:
            # Can't compare - give neutral score
            mora_scores.append(50.0)
        elif user_level == ref_level:
            # Pattern matches - now check how close the actual pitch is
            if user_mora['median_f0'] and ref_mora['median_f0']:
                # Compare in semitones
                user_st = 12 * np.log2(user_mora['median_f0'] / 100)  # Relative to 100Hz
                ref_st = 12 * np.log2(ref_mora['median_f0'] / 100)
                diff = abs(user_st - ref_st)

                # Score: 100 if exact, decreasing with difference
                # 3 semitones difference = ~70 score
                score = max(0, 100 - diff * 10)
                mora_scores.append(score)
            else:
                mora_scores.append(80.0)  # Pattern matches but can't measure precisely
        else:
            # Pattern doesn't match - this is a problem
            problem_morae.append(i)
            mora_scores.append(30.0)  # Low score for wrong pattern

    user_pattern_str = ''.join(user_pattern)
    ref_pattern_str = ''.join(ref_pattern)
    pattern_match = user_pattern_str == ref_pattern_str

    overall_score = np.mean(mora_scores) if mora_scores else 50.0

    return {
        'mora_scores': mora_scores,
        'pattern_match': pattern_match,
        'user_pattern': user_pattern_str,
        'ref_pattern': ref_pattern_str,
        'problem_morae': problem_morae,
        'overall_score': overall_score
    }


def analyze_mora_pronunciation(
    user_audio: np.ndarray,
    ref_audio: np.ndarray,
    sr: int,
    text: str
) -> Dict:
    """
    Complete mora-level pronunciation analysis.

    Args:
        user_audio: User's audio
        ref_audio: Reference audio
        sr: Sample rate
        text: Japanese text (transcription)

    Returns:
        Comprehensive analysis results
    """
    # Convert text to morae using MeCab for accurate kanji readings
    morae, reading = text_to_morae_with_reading(text)

    if len(morae) == 0:
        return {
            'morae': [],
            'num_morae': 0,
            'reading': '',
            'user_pitch': [],
            'ref_pitch': [],
            'comparison': {},
            'feedback': "No Japanese text detected for analysis."
        }

    num_morae = len(morae)

    # Estimate mora boundaries for both audio files
    user_boundaries = estimate_mora_boundaries(user_audio, sr, num_morae, method='energy')
    ref_boundaries = estimate_mora_boundaries(ref_audio, sr, num_morae, method='energy')

    # Extract pitch per mora
    user_pitch = extract_pitch_per_mora(user_audio, sr, user_boundaries)
    ref_pitch = extract_pitch_per_mora(ref_audio, sr, ref_boundaries)

    # Compare
    comparison = compare_mora_pitch(user_pitch, ref_pitch)

    # Generate feedback
    feedback_lines = []

    if comparison['pattern_match']:
        feedback_lines.append(f"Pitch pattern matches: {comparison['ref_pattern']}")
    else:
        feedback_lines.append(f"Your pattern: {comparison['user_pattern']}")
        feedback_lines.append(f"Target pattern: {comparison['ref_pattern']}")

        if comparison['problem_morae']:
            for idx in comparison['problem_morae']:
                if idx < len(morae):
                    mora = morae[idx]
                    user_level = comparison['user_pattern'][idx] if idx < len(comparison['user_pattern']) else '?'
                    ref_level = comparison['ref_pattern'][idx] if idx < len(comparison['ref_pattern']) else '?'

                    if ref_level == 'H' and user_level == 'L':
                        feedback_lines.append(f"  Mora {idx+1} '{mora}': should be HIGH, you said LOW")
                    elif ref_level == 'L' and user_level == 'H':
                        feedback_lines.append(f"  Mora {idx+1} '{mora}': should be LOW, you said HIGH")

    return {
        'morae': morae,
        'num_morae': num_morae,
        'reading': reading,
        'user_pitch': user_pitch,
        'ref_pitch': ref_pitch,
        'comparison': comparison,
        'feedback': '\n'.join(feedback_lines)
    }


def create_mora_pitch_visualization(
    morae: List[str],
    user_pitch: List[Dict],
    ref_pitch: List[Dict],
    output_path: str = None
) -> Optional[str]:
    """
    Create a visualization of mora-level pitch comparison.

    Args:
        morae: List of mora strings
        user_pitch: User's pitch info per mora
        ref_pitch: Reference pitch info per mora
        output_path: Path to save image (optional)

    Returns:
        Path to saved image, or None if not saved
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')

    # Try to set Japanese font
    import platform
    system = platform.system()

    jp_fonts = []
    if system == 'Windows':
        jp_fonts = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'MS Mincho']
    elif system == 'Darwin':  # macOS
        jp_fonts = ['Hiragino Sans', 'Hiragino Kaku Gothic Pro', 'Osaka']
    else:  # Linux
        jp_fonts = ['Noto Sans CJK JP', 'IPAGothic', 'TakaoPGothic']

    # Try to find an available Japanese font
    from matplotlib import font_manager
    available_fonts = [f.name for f in font_manager.fontManager.ttflist]

    jp_font = None
    for font in jp_fonts:
        if font in available_fonts:
            jp_font = font
            break

    if jp_font:
        plt.rcParams['font.family'] = jp_font
    else:
        # Fallback - try to use any font that might support Japanese
        plt.rcParams['font.family'] = 'sans-serif'

    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.arange(len(morae))
    width = 0.35

    # Extract pitch values
    user_pitches = []
    ref_pitches = []

    for i in range(len(morae)):
        if i < len(user_pitch) and user_pitch[i]['median_f0']:
            user_pitches.append(user_pitch[i]['median_f0'])
        else:
            user_pitches.append(0)

        if i < len(ref_pitch) and ref_pitch[i]['median_f0']:
            ref_pitches.append(ref_pitch[i]['median_f0'])
        else:
            ref_pitches.append(0)

    # Plot bars
    bars1 = ax.bar(x - width/2, ref_pitches, width, label='Reference', color='blue', alpha=0.7)
    bars2 = ax.bar(x + width/2, user_pitches, width, label='Your pronunciation', color='red', alpha=0.7)

    # Labels
    ax.set_xlabel('Mora')
    ax.set_ylabel('Pitch (Hz)')
    ax.set_title('Mora-level Pitch Comparison')
    ax.set_xticks(x)
    from matplotlib import font_manager as _fm
    _jp = next((f.name for f in _fm.fontManager.ttflist
                    if any(k in f.name for k in ['Noto', 'CJK', 'Gothic', 'Mincho', 'IPA', 'Meiryo'])), None)
    ax.set_xticklabels(morae, fontsize=14, fontfamily=_jp if _jp else 'DejaVu Sans')


    ax.legend()

    # Add H/L labels
    for i, (ref_p, user_p) in enumerate(zip(ref_pitch, user_pitch)):
        if i < len(morae):
            ref_level = ref_p.get('pitch_level', '?')
            user_level = user_p.get('pitch_level', '?')

            # Color code: green if match, red if not
            color = 'green' if ref_level == user_level else 'red'

            if ref_pitches[i] > 0:
                ax.annotate(ref_level, (i - width/2, ref_pitches[i] + 10),
                           ha='center', fontsize=10, color='blue')
            if user_pitches[i] > 0:
                ax.annotate(user_level, (i + width/2, user_pitches[i] + 10),
                           ha='center', fontsize=10, color=color)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.close()
        return None
