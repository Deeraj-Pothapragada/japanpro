"""
GPT-5-mini vision integration for spectrogram analysis and feedback generation.
Uses OpenAI's Responses API.
"""

import base64
from pathlib import Path
from typing import Dict, Optional
from openai import OpenAI


def encode_image_to_base64(image_path: str) -> str:
    """
    Encode image file to base64 string.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Base64 encoded string
    """
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def analyze_spectrograms_with_gpt5(
    comparison_image_path: str,
    word: str,
    reading: str,
    expected_pattern: str,
    quantitative_scores: Dict,
    api_key: Optional[str] = None
) -> str:
    """
    Use GPT-5-mini's vision capabilities to analyze spectrogram comparison
    and generate pedagogical feedback.
    
    Uses OpenAI Responses API format.
    
    Args:
        comparison_image_path: Path to comparison spectrogram image
        word: Japanese word being practiced
        reading: Reading (hiragana) of the word
        expected_pattern: Expected pitch accent pattern
        quantitative_scores: Dictionary with scoring metrics
        api_key: OpenAI API key (optional, uses env var if not provided)
        
    Returns:
        AI-generated feedback text
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    
    # Encode image
    image_base64 = encode_image_to_base64(comparison_image_path)
    
    # Build the prompt
    prompt = f"""You are a Japanese pronunciation expert analyzing spectrograms to help language learners.

**Word being practiced**: {word} ({reading})
**Expected pitch accent pattern**: {expected_pattern}

**Quantitative Analysis Results**:
- Overall Similarity Score: {quantitative_scores.get('similarity_score', 'N/A'):.1f}/100
- Mora Timing Score: {quantitative_scores.get('timing_score', 'N/A'):.1f}/100
- Pitch Pattern Score: {quantitative_scores.get('pitch_score', 'N/A'):.1f}/100
- Detected Pitch Pattern: {quantitative_scores.get('detected_pattern', 'N/A')}

The image shows two mel-spectrograms stacked vertically:
- **TOP**: Reference pronunciation by a native Japanese speaker
- **BOTTOM**: Learner's pronunciation attempt

Please provide helpful feedback:

1. **Visual Comparison** (2-3 sentences): What specific differences do you observe between the spectrograms? Look at:
   - Frequency distribution (horizontal bands)
   - Temporal patterns (length/duration of segments)
   - Energy distribution (brightness patterns)

2. **Pitch Accent Assessment**: Based on the pitch pattern scores and visual analysis, comment on whether the learner's pitch contour matches the expected {expected_pattern} pattern.

3. **Actionable Suggestions** (2-3 bullet points): Provide specific, encouraging tips for improvement.

4. **Positive Observations**: Note what the learner is doing well.

Keep your response concise, encouraging, and pedagogically useful. Use simple language appropriate for language learners."""

    # Call GPT-5-mini using Responses API format
    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}"
                    },
                    {
                        "type": "input_text",
                        "text": prompt
                    }
                ]
            }
        ],
        reasoning={
            "effort": "minimal"  # Fast response for interactive use
        },
        text={
            "verbosity": "medium"
        },
        max_output_tokens=1024
    )
    
    return response.output_text


def analyze_pitch_contour_with_gpt5(
    pitch_image_path: str,
    word: str,
    reading: str,
    expected_pattern: str,
    api_key: Optional[str] = None
) -> str:
    """
    Analyze pitch contour comparison image with GPT-5-mini.
    
    Args:
        pitch_image_path: Path to pitch contour comparison image
        word: Japanese word
        reading: Hiragana reading
        expected_pattern: Expected pitch pattern
        api_key: OpenAI API key
        
    Returns:
        AI-generated pitch analysis
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    
    image_base64 = encode_image_to_base64(pitch_image_path)
    
    pattern_descriptions = {
        'heiban': 'starts low, rises, then stays relatively flat (平板型)',
        'atamadaka': 'starts high on the first mora, then drops and stays low (頭高型)',
        'nakadaka': 'starts low, rises to a peak in the middle, then drops (中高型)',
        'odaka': 'starts low, rises, and stays high until dropping on a following particle (尾高型)'
    }
    
    pattern_desc = pattern_descriptions.get(expected_pattern, expected_pattern)
    
    prompt = f"""Analyze this Japanese pitch contour comparison for the word {word} ({reading}).

Expected pattern: {expected_pattern} - {pattern_desc}

The graph shows:
- Blue line: Native speaker's pitch contour (reference)
- Red line: Learner's pitch contour (attempt)
- Y-axis: Pitch in semitones (higher = higher pitch)
- X-axis: Time in seconds

Provide a brief analysis (3-4 sentences) of how well the learner's pitch matches the native speaker's pattern. Focus on:
1. Does the overall shape match?
2. Are the high and low points in similar positions?
3. Any specific areas to work on?

Be encouraging and specific."""

    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}"
                    },
                    {
                        "type": "input_text", 
                        "text": prompt
                    }
                ]
            }
        ],
        reasoning={"effort": "minimal"},
        text={"verbosity": "low"},
        max_output_tokens=512
    )
    
    return response.output_text


def get_pronunciation_tips(
    word: str,
    reading: str,
    pitch_pattern: str,
    num_morae: int,
    api_key: Optional[str] = None
) -> str:
    """
    Get general pronunciation tips for a word (no image required).
    
    Args:
        word: Japanese word
        reading: Hiragana reading
        pitch_pattern: Pitch pattern type
        num_morae: Number of morae
        api_key: OpenAI API key
        
    Returns:
        Pronunciation tips
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    
    prompt = f"""Provide brief pronunciation tips for the Japanese word:

Word: {word}
Reading: {reading}
Pitch pattern: {pitch_pattern}
Number of morae: {num_morae}

Give 3-4 practical tips in bullet points, covering:
- How to produce the correct pitch pattern
- Common mistakes to avoid
- Mora timing (each mora should be equal length)

Keep it concise and helpful for language learners."""

    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt,
        reasoning={"effort": "minimal"},
        text={"verbosity": "low"},
        max_output_tokens=400
    )
    
    return response.output_text


# Alternative function using base64 directly (no file save needed)
def analyze_spectrograms_from_base64(
    spectrogram_base64: str,
    word: str,
    reading: str,
    expected_pattern: str,
    quantitative_scores: Dict,
    api_key: Optional[str] = None
) -> str:
    """
    Analyze spectrogram from base64 string directly.
    
    Args:
        spectrogram_base64: Base64 encoded PNG image
        word: Japanese word
        reading: Hiragana reading  
        expected_pattern: Expected pitch pattern
        quantitative_scores: Scoring metrics
        api_key: OpenAI API key
        
    Returns:
        AI feedback text
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    
    prompt = f"""You are a Japanese pronunciation expert analyzing spectrograms.

**Word**: {word} ({reading})
**Expected pitch pattern**: {expected_pattern}

**Scores**:
- Similarity: {quantitative_scores.get('similarity_score', 'N/A'):.1f}/100
- Timing: {quantitative_scores.get('timing_score', 'N/A'):.1f}/100  
- Pitch: {quantitative_scores.get('pitch_score', 'N/A'):.1f}/100

The image shows:
- TOP: Native speaker reference
- BOTTOM: Learner's attempt

Provide brief, encouraging feedback on:
1. Visual differences in the spectrograms
2. Pitch accent assessment
3. 2-3 improvement tips
4. What's going well"""

    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{spectrogram_base64}"
                    },
                    {
                        "type": "input_text",
                        "text": prompt
                    }
                ]
            }
        ],
        reasoning={"effort": "minimal"},
        text={"verbosity": "medium"},
        max_output_tokens=800
    )
    
    return response.output_text


def analyze_general_pronunciation(
    comparison_image_path: str,
    text: str,
    quantitative_scores: Dict,
    api_key: Optional[str] = None
) -> str:
    """
    Analyze pronunciation for any Japanese sentence (general feedback).

    Uses GPT-5-mini vision to compare spectrograms without requiring
    ground truth pitch accent patterns.

    Args:
        comparison_image_path: Path to comparison spectrogram image
        text: Japanese text being practiced
        quantitative_scores: Dictionary with scoring metrics
        api_key: OpenAI API key

    Returns:
        AI-generated feedback text
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    # Encode image
    image_base64 = encode_image_to_base64(comparison_image_path)

    # Build the prompt
    prompt = f"""You are a Japanese pronunciation expert analyzing spectrograms to help language learners.

**Text being practiced**: {text}

**Quantitative Analysis Results**:
- Overall Similarity Score: {quantitative_scores.get('similarity_score', 'N/A'):.1f}/100
- Pitch Similarity: {quantitative_scores.get('pitch_score', 'N/A'):.1f}/100

The image shows two mel-spectrograms stacked vertically:
- **TOP**: Reference pronunciation (AI-generated from transcription)
- **BOTTOM**: Learner's pronunciation attempt

Please provide helpful feedback:

1. **Visual Comparison** (2-3 sentences): What specific differences do you observe between the spectrograms? Look at:
   - Frequency distribution (horizontal bands showing formants)
   - Temporal patterns (rhythm and timing)
   - Energy distribution (brightness/intensity patterns)

2. **Pronunciation Assessment**: Based on visual analysis, how closely does the learner's pronunciation match the reference? Focus on rhythm, intonation, and clarity.

3. **Actionable Suggestions** (2-3 bullet points): Provide specific, encouraging tips for improvement.

4. **Positive Observations**: Note what the learner is doing well.

Keep your response concise, encouraging, and pedagogically useful. Use simple language appropriate for language learners."""

    # Call GPT-5-mini using Responses API format
    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}"
                    },
                    {
                        "type": "input_text",
                        "text": prompt
                    }
                ]
            }
        ],
        reasoning={
            "effort": "minimal"
        },
        text={
            "verbosity": "medium"
        },
        max_output_tokens=1024
    )

    return response.output_text
