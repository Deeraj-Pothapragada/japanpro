"""
GPT-4o-mini vision integration for spectrogram analysis and feedback generation.
Uses OpenAI's standard chat completions API with image input.
"""

import base64
from typing import Dict, Optional
from openai import OpenAI


def encode_image_to_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def analyze_spectrograms_with_vision(
    comparison_image_path: str,
    word: str,
    reading: str,
    expected_pattern: str,
    quantitative_scores: Dict,
    api_key: Optional[str] = None
) -> str:
    """
    Use GPT-4o-mini vision to analyze a spectrogram comparison image and
    generate pedagogical feedback.

    Args:
        comparison_image_path: Path to comparison spectrogram image
        word: Japanese word being practiced
        reading: Hiragana reading of the word
        expected_pattern: Expected pitch accent pattern
        quantitative_scores: Dictionary with scoring metrics
        api_key: OpenAI API key (optional, uses env var if not provided)

    Returns:
        AI-generated feedback text
    """
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    image_base64 = encode_image_to_base64(comparison_image_path)

    prompt = f"""You are a Japanese pronunciation expert analyzing spectrograms to help language learners.

**Word being practiced**: {word} ({reading})
**Expected pitch accent pattern**: {expected_pattern}

**Quantitative Analysis Results**:
- Overall Similarity Score: {quantitative_scores.get('similarity_score', 'N/A'):.1f}/100
- Mora Timing Score: {quantitative_scores.get('timing_score', 'N/A'):.1f}/100
- Pitch Pattern Score: {quantitative_scores.get('pitch_score', 'N/A'):.1f}/100
- Detected Pitch Pattern: {quantitative_scores.get('detected_pattern', 'N/A')}

The image shows two mel-spectrograms stacked vertically:
- **TOP**: Reference pronunciation (human recording)
- **BOTTOM**: Learner's pronunciation attempt

Please provide helpful feedback:

1. **Visual Comparison** (2-3 sentences): What specific differences do you observe? Look at:
   - Frequency distribution (horizontal bands)
   - Temporal patterns (length/duration of segments)
   - Energy distribution (brightness patterns)

2. **Pitch Accent Assessment**: Based on the scores and visual analysis, comment on whether the learner's pitch contour matches the expected {expected_pattern} pattern.

3. **Actionable Suggestions** (2-3 bullet points): Specific, encouraging tips for improvement.

4. **Positive Observations**: Note what the learner is doing well.

Keep your response concise, encouraging, and pedagogically useful."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        max_tokens=1024
    )

    return response.choices[0].message.content


def analyze_pitch_contour_with_vision(
    pitch_image_path: str,
    word: str,
    reading: str,
    expected_pattern: str,
    api_key: Optional[str] = None
) -> str:
    """
    Analyze a pitch contour comparison image with GPT-4o-mini.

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

Expected pattern: {expected_pattern} — {pattern_desc}

The graph shows:
- Blue line: Reference pitch contour (human recording)
- Red line: Learner's pitch contour
- Y-axis: Pitch in semitones (higher = higher pitch)
- X-axis: Time in seconds

Provide a brief analysis (3-4 sentences):
1. Does the overall shape match?
2. Are the high and low points in similar positions?
3. Any specific areas to work on?

Be encouraging and specific."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        max_tokens=512
    )

    return response.choices[0].message.content


def get_pronunciation_tips(
    word: str,
    reading: str,
    pitch_pattern: str,
    num_morae: int,
    api_key: Optional[str] = None
) -> str:
    """
    Get general pronunciation tips for a word (text-only, no image).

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

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400
    )

    return response.choices[0].message.content


def analyze_general_pronunciation(
    text: str,
    quantitative_scores: Dict,
    api_key: Optional[str] = None
) -> str:
    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    transcript_section = ""
    if quantitative_scores.get('stt_transcript') and quantitative_scores.get('expected_text'):
        transcript_section = f"""
**Speech Recognition Comparison**:
- What was heard (hiragana): {quantitative_scores['stt_transcript']}
- Expected (hiragana):       {quantitative_scores['expected_text']}
- Transcription Score: {quantitative_scores.get('stt_score', 'N/A')}/100
"""

    pattern_section = ""
    if quantitative_scores.get('user_pattern') and quantitative_scores.get('ref_pattern'):
        problem = quantitative_scores.get('problem_morae', [])
        morae = quantitative_scores.get('morae', [])
        problem_names = [morae[i] for i in problem if i < len(morae)]
        pattern_section = f"""
**Mora Pitch Pattern**:
- Your pattern:   {quantitative_scores['user_pattern']}
- Target pattern: {quantitative_scores['ref_pattern']}
- Pitch Accent Score: {quantitative_scores.get('mora_score', 'N/A')}/100
{"- Problem morae: " + ", ".join(problem_names) if problem_names else "- All morae matched!"}
"""

    prompt = f"""You are a Japanese pronunciation expert helping a language learner.

**Text practiced**: {text}
{transcript_section}{pattern_section}
Based on the transcription comparison and pitch pattern data above:
1. **Assessment**: How accurately did the learner pronounce the sentence?
2. **Key Issues** (if any): What specific sounds or patterns need work?
3. **Suggestions** (2-3 bullet points): Actionable tips for improvement.
4. **Encouragement**: Note one thing they did well.

Be concise, encouraging, and specific."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512
    )
    return response.choices[0].message.content
