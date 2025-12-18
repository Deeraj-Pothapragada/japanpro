# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Japanese Pronunciation Trainer - An AI-powered Streamlit web application for practicing Japanese pronunciation. Record any Japanese sentence, get it transcribed, compare it to AI-generated reference pronunciation, and receive detailed feedback.

**Core Technology Stack:**
- Deepgram Nova-3 (speech-to-text) for transcribing user recordings
- OpenAI TTS (gpt-4o-mini-tts) for generating reference pronunciation
- OpenAI GPT-5-mini (Responses API) for AI-powered feedback on spectrograms
- Librosa for audio processing and spectrogram generation
- Streamlit for the web interface
- DTW (Dynamic Time Warping) for pronunciation comparison

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
cd app
streamlit run main_tts.py

# Set API keys (required)
export OPENAI_API_KEY="your-openai-key"
export DEEPGRAM_API_KEY="your-deepgram-key"
# Or on Windows:
set OPENAI_API_KEY=your-openai-key
set DEEPGRAM_API_KEY=your-deepgram-key

# Test individual modules
cd app
python tts_generator.py  # Test TTS
python transcription.py   # Test transcription (needs audio file)
```

## Architecture

### Application Flow

1. User records any Japanese sentence using `st.audio_input`
2. Deepgram transcribes the audio to text
3. User can edit the transcription if needed
4. OpenAI TTS generates reference pronunciation from the transcription
5. DTW and pitch analysis compare user audio to reference
6. GPT-5-mini provides visual feedback on spectrograms

**Entry point:** `app/main_tts.py`

### Module Responsibilities

**app/main_tts.py**
- Streamlit UI with two-column layout (user left, reference right)
- Session state management for audio, transcription, and reference
- Coordinates flow: record → transcribe → generate reference → analyze
- Simplified sidebar with only API keys, voice selection, and speaking style

**app/transcription.py**
- Deepgram integration for speech-to-text
- Uses Nova-3 general model for Japanese transcription
- `get_japanese_transcription()` - Main function used by UI
- Handles audio bytes from Streamlit's audio_input widget

**app/tts_generator.py**
- `TTSAudioGenerator` class with caching mechanism
- Generates reference audio via OpenAI TTS API
- Four speaking styles: 'clear', 'slow', 'natural', 'pitch_focus'
- Caches generated audio (default: `cache/tts/`) using MD5 keys
- Can use pitch-specific instructions but now primarily used for general sentences

**app/feedback.py**
- GPT-5-mini vision integration using OpenAI **Responses API**
- `analyze_general_pronunciation()` - Main feedback function for any sentence
- `analyze_spectrograms_with_gpt5()` - Legacy pitch-accent specific feedback
- **IMPORTANT**: Uses `client.responses.create()` not `client.chat.completions.create()`
- Input format requires `input_image` and `input_text` content types
- Reasoning effort set to "minimal" for fast interactive responses

**app/spectrogram.py**
- Mel-spectrogram generation with librosa
- Creates comparison images (reference on top, user on bottom)
- Pitch contour visualization (blue = reference, red = user)
- All plots use 'Agg' backend for Streamlit compatibility

**app/alignment.py**
- DTW-based similarity scoring using MFCC features
- `compute_dtw_alignment()` - Main similarity function
- Pitch extraction and comparison (informational only for general sentences)
- Contains pitch pattern classification functions (legacy, for reference)

**app/audio_processor.py**
- Audio loading/preprocessing utilities
- Handles bytes from Streamlit file uploader
- Normalization and silence trimming
- F0 (pitch) extraction using librosa.pyin

### User Flow

1. **Record**: Use `st.audio_input` to record Japanese speech
2. **Transcribe**: Click "Transcribe" to convert audio to text via Deepgram
3. **Edit**: Correct transcription if needed in editable text area
4. **Generate Reference**: TTS creates native pronunciation from transcription
5. **Analyze**: Compare user audio to reference with DTW and pitch analysis
6. **Review Feedback**: View spectrograms, pitch contours, and AI suggestions

### API Usage Patterns

**Deepgram Transcription (transcription.py)**
```python
from deepgram import DeepgramClient, PrerecordedOptions

deepgram = DeepgramClient(api_key)
options = PrerecordedOptions(
    model="nova-3-general",
    language="ja",
    smart_format=True
)
response = deepgram.listen.rest.v("1").transcribe_file(payload, options)
transcript = response.results.channels[0].alternatives[0].transcript
```

**TTS Generation (tts_generator.py)**
```python
response = client.audio.speech.create(
    model="gpt-4o-mini-tts",
    voice="nova",  # or coral, sage, shimmer
    input=text,
    instructions="<speaking style guidance>",
    response_format="wav"
)
```

**GPT-5-mini Vision Feedback (feedback.py)**
```python
response = client.responses.create(
    model="gpt-5-mini",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
            {"type": "input_text", "text": prompt}
        ]
    }],
    reasoning={"effort": "minimal"},
    text={"verbosity": "medium"},
    max_output_tokens=1024
)
# Access result: response.output_text
```

### Scoring System

Two-component scoring:
- **DTW Similarity**: Cosine distance between MFCC features (primary metric)
- **Pitch Similarity**: Correlation between pitch contours (informational)

## Key Implementation Details

- **Sample rate**: Fixed at 22050 Hz throughout the pipeline
- **Spectrogram params**: 128 mel bands, 2048 FFT, 512 hop length, 8kHz max freq
- **MFCC**: 13 coefficients for DTW alignment
- **Pitch extraction**: librosa.pyin with 50-500 Hz range (Japanese speech)
- **Temporary files**: Comparison images saved to temp files, passed to GPT-5-mini, then deleted
- **Caching**: TTS audio cached by MD5(text|voice|style) to avoid redundant API calls

## Environment Setup

Required environment variables:
- `OPENAI_API_KEY` - Must have access to gpt-4o-mini-tts and gpt-5-mini
- `DEEPGRAM_API_KEY` - For speech-to-text transcription

Dependencies are in requirements.txt. Core packages: streamlit, librosa, openai>=1.50.0, deepgram-sdk>=3.0.0, soundfile, matplotlib, pillow.

## Development Notes

- The app uses session state (`st.session_state`) to persist audio, transcription, and reference between UI interactions
- **Important session state keys**: `user_audio`, `user_audio_bytes`, `ref_audio`, `transcription`, `corrected_transcription`
- `st.audio_input` widget is used for recording (requires Streamlit >= 1.28.0)
- Voice options: 'nova', 'coral', 'sage', 'shimmer' work best for Japanese (see tts_generator.py)
- Speaking styles: 'clear' (recommended), 'slow', 'natural', 'pitch_focus'
- All matplotlib plots must use 'Agg' backend (set in spectrogram.py:10) for Streamlit compatibility
- Image comparisons always show reference on top, user on bottom (feedback.py expects this order)
- Deepgram's Nova-3 model is optimized for general transcription across languages
- The app now supports any Japanese sentence, not just pre-defined words
