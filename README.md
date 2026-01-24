# Japanese Pronunciation Trainer

AI-powered Japanese pronunciation practice using speech recognition, spectrogram analysis, and vision-based AI feedback.

## Key Features

- **Speech-to-Text**: Record any Japanese sentence and get it transcribed via Deepgram Nova-3
- **TTS Reference Audio**: Generate native-quality pronunciation using OpenAI's `gpt-4o-mini-tts`
- **Visual Feedback**: Side-by-side mel-spectrogram and pitch contour comparison
- **AI Analysis**: GPT-5-mini vision analyzes spectrograms and provides pedagogical feedback
- **No Corpus Required**: Everything generated on-demand

## Quick Start

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
cd app
streamlit run main_tts.py
```

API keys (OpenAI and Deepgram) are entered in the app sidebar after launching.

## Project Structure

```
app/
├── main_tts.py         # Streamlit UI entry point
├── tts_generator.py    # OpenAI TTS reference generation
├── transcription.py    # Deepgram speech-to-text
├── spectrogram.py      # Mel-spectrogram visualization
├── alignment.py        # DTW scoring & pitch analysis
├── feedback.py         # GPT-5-mini vision feedback
└── audio_processor.py  # Audio loading/preprocessing
```

---

## How It Works

### Application Flow

1. **Record** → User records Japanese speech via browser microphone
2. **Transcribe** → Deepgram Nova-3 converts speech to text
3. **Edit** → User can correct the transcription if needed
4. **Generate Reference** → OpenAI TTS creates native pronunciation
5. **Compare** → DTW alignment + pitch analysis compares the two
6. **Feedback** → GPT-5-mini vision analyzes spectrograms

---

## Python Libraries & Technical Details

### 1. Voice Generation (OpenAI TTS)

**Library**: `openai` (>=1.50.0)

Reference audio is generated using OpenAI's `gpt-4o-mini-tts` model with instructional prompts for proper Japanese pronunciation.

```python
# app/tts_generator.py
from openai import OpenAI

client = OpenAI()
response = client.audio.speech.create(
    model="gpt-4o-mini-tts",
    voice="nova",  # Best voices for Japanese: nova, coral, sage, shimmer
    input="こんにちは",
    instructions="""
        You are a professional Japanese language teacher.
        Speak in standard Tokyo Japanese (標準語).
        Use correct pitch accent patterns.
        Speak clearly and distinctly for language learners.
    """,
    response_format="wav"
)
```

**Speaking Styles**:
- `clear` - Distinct pronunciation for teaching
- `slow` - Deliberate pace for beginners
- `natural` - Conversational speed
- `pitch_focus` - Exaggerated pitch contours

Generated audio is cached using MD5 hashes of `text|voice|style` to avoid redundant API calls.

---

### 2. Mel-Spectrogram Generation

**Library**: `librosa` (>=0.10.0)

Mel-spectrograms visualize audio as frequency (y-axis) over time (x-axis), with color intensity showing energy. This representation is ideal for comparing pronunciation patterns.

```python
# app/spectrogram.py
import librosa

def generate_mel_spectrogram(y, sr):
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,      # Number of mel frequency bands
        n_fft=2048,      # FFT window size
        hop_length=512,  # Samples between frames
        fmax=8000        # Max frequency (covers speech range)
    )
    S_db = librosa.power_to_db(S, ref=np.max)  # Convert to decibels
    return S_db
```

**Parameters**:
- **n_mels=128**: Mel bands spanning 0-8kHz (covers formants and harmonics)
- **n_fft=2048**: ~93ms window at 22050Hz (good frequency resolution)
- **hop_length=512**: ~23ms steps (good time resolution)
- **fmax=8000**: Human speech rarely exceeds 8kHz

Spectrograms are rendered using `matplotlib` with the `viridis` colormap and displayed via `librosa.display.specshow()`.

---

### 3. Pitch Pattern Extraction

**Library**: `librosa` (pYIN algorithm)

Pitch (F0) is extracted using the pYIN algorithm, which is robust for speech. Japanese pitch accent requires tracking pitch contours across morae.

```python
# app/audio_processor.py
import librosa

def extract_f0(y, sr):
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=50,   # Minimum pitch (Hz) - covers low male voices
        fmax=500,  # Maximum pitch (Hz) - covers high female voices
        sr=sr
    )

    # Convert to semitones relative to mean (normalizes across speakers)
    mean_f0 = np.nanmean(f0[~np.isnan(f0)])
    f0_semitones = 12 * np.log2(f0 / mean_f0)

    return {
        'f0_hz': f0,
        'f0_semitones': f0_semitones,
        'voiced_flag': voiced_flag,
        'mean_f0': mean_f0
    }
```

**Pitch Pattern Classification** (for individual words):

| Pattern | Japanese | Description |
|---------|----------|-------------|
| Heiban (平板) | Flat | Low-High-High... no drop |
| Atamadaka (頭高) | Head-high | High on first mora, then drops |
| Nakadaka (中高) | Mid-high | Low-High-Low pattern |
| Odaka (尾高) | Tail-high | Rises, drops on following particle |

---

### 4. Pronunciation Comparison (DTW)

**Library**: `librosa` (Dynamic Time Warping)

DTW aligns two audio sequences of different lengths by finding the optimal warping path, then computes a similarity score.

```python
# app/alignment.py
import librosa

def compute_dtw_alignment(user_audio, ref_audio, sr):
    # Extract MFCC features (13 coefficients capture spectral shape)
    user_mfcc = librosa.feature.mfcc(y=user_audio, sr=sr, n_mfcc=13)
    ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=sr, n_mfcc=13)

    # Compute DTW with cosine distance
    D, wp = librosa.sequence.dtw(
        X=user_mfcc,
        Y=ref_mfcc,
        metric='cosine',
        backtrack=True
    )

    # Normalized distance → similarity score (0-100)
    normalized_distance = D[-1, -1] / len(wp)
    similarity_score = max(0, min(100, 100 - normalized_distance * 15))

    return {
        'similarity_score': similarity_score,
        'warping_path': wp,
        'cost_matrix': D
    }
```

**Why MFCC + DTW?**
- **MFCC** (Mel-Frequency Cepstral Coefficients) capture the spectral envelope of speech, which represents phonetic content
- **DTW** handles timing differences between recordings (user might speak faster/slower)
- **Cosine distance** measures shape similarity regardless of absolute magnitude

**Pitch Similarity** is calculated separately using correlation between pitch contours:

```python
correlation = np.corrcoef(user_pitch, ref_pitch)[0, 1]
pitch_score = (correlation + 1) * 50  # Map -1...1 to 0...100
```

---

### 5. AI Feedback Generation (GPT-5-mini Vision)

**Library**: `openai` (Responses API)

GPT-5-mini analyzes the spectrogram comparison image to provide pedagogical feedback.

**Inspiration**: This approach is inspired by the paper ["Vision Language Models Are Few-Shot Audio Spectrogram Classifiers"](https://arxiv.org/abs/2411.12058) (Dixit, Heller, & Donahue, 2024), which demonstrated that vision-language models can effectively analyze audio content through spectrogram images, achieving performance comparable to human experts.

```python
# app/feedback.py
from openai import OpenAI

def analyze_general_pronunciation(comparison_image_path, text, scores, api_key):
    client = OpenAI(api_key=api_key)

    # Encode image to base64
    with open(comparison_image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")

    prompt = f"""You are a Japanese pronunciation expert.

    Text being practiced: {text}
    Similarity Score: {scores['similarity_score']:.1f}/100

    The image shows two mel-spectrograms:
    - TOP: Reference pronunciation
    - BOTTOM: Learner's attempt

    Provide feedback on:
    1. Visual differences in the spectrograms
    2. Pronunciation assessment
    3. Actionable improvement tips
    4. What the learner is doing well"""

    # Uses OpenAI Responses API (not chat completions)
    response = client.responses.create(
        model="gpt-5-mini",
        input=[{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{image_base64}"},
                {"type": "input_text", "text": prompt}
            ]
        }],
        reasoning={"effort": "minimal"},  # Fast for interactive use
        max_output_tokens=1024
    )

    return response.output_text
```

**Note**: The app uses the **Responses API** format (`client.responses.create`) with `input_image` and `input_text` content types, not the chat completions API.

---

### 6. Speech-to-Text (Deepgram)

**Library**: `deepgram-sdk` (>=3.0.0)

User recordings are transcribed using Deepgram's Nova-3 model optimized for Japanese.

```python
# app/transcription.py
from deepgram import DeepgramClient, PrerecordedOptions

def get_japanese_transcription(audio_bytes, api_key):
    client = DeepgramClient(api_key)

    options = PrerecordedOptions(
        model="nova-3-general",  # General model works well for Japanese
        language="ja",
        smart_format=True
    )

    response = client.listen.rest.v("1").transcribe_file(
        {"buffer": audio_bytes, "mimetype": "audio/wav"},
        options
    )

    return response.results.channels[0].alternatives[0].transcript
```

---

## Audio Processing Pipeline

**Library**: `librosa`, `soundfile`

All audio is processed at a fixed sample rate of **22050 Hz** for consistency.

```python
# app/audio_processor.py
def load_audio_from_bytes(audio_bytes, sr=22050):
    audio_io = io.BytesIO(audio_bytes)
    y, loaded_sr = sf.read(audio_io)

    # Resample if needed
    if loaded_sr != sr:
        y = librosa.resample(y, orig_sr=loaded_sr, target_sr=sr)

    # Convert stereo to mono
    if len(y.shape) > 1:
        y = np.mean(y, axis=1)

    return y.astype(np.float32), sr

def preprocess_audio(y, sr, normalize=True, trim_silence=True):
    if normalize:
        y = librosa.util.normalize(y)

    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=30)  # Remove silence
        y = np.pad(y, (int(0.05*sr), int(0.05*sr)), mode='constant')  # Add padding

    return y
```

---

## Dependencies Summary

| Library | Purpose |
|---------|---------|
| `librosa` | Audio analysis (MFCC, spectrograms, DTW, pitch extraction) |
| `numpy` | Numerical operations |
| `scipy` | Signal processing utilities |
| `soundfile` | Audio file I/O |
| `matplotlib` | Spectrogram visualization |
| `streamlit` | Web interface |
| `openai` | TTS generation + GPT-5-mini vision feedback |
| `deepgram-sdk` | Speech-to-text transcription |
| `fugashi` + `unidic-lite` | Japanese text processing (kanji readings) |

---

## API Requirements

- **OpenAI API Key** with access to:
  - `gpt-4o-mini-tts` (text-to-speech)
  - `gpt-5-mini` (vision analysis)
- **Deepgram API Key** for speech-to-text

---

## Limitations

### Pitch Accent Patterns Are Extracted, Not Looked Up

The app displays pitch patterns (e.g., `LHLL`) for both the reference and user audio. However, these patterns are **extracted from the audio using `librosa.pyin`**, not looked up from a pitch accent dictionary.

**How it currently works:**
1. TTS generates reference audio from the transcription
2. `librosa.pyin` extracts pitch (F0) from both user and reference audio
3. Each mora is classified as High (H) or Low (L) based on whether its pitch is above or below the median
4. The "expected" pattern comes from what the TTS actually produced

**The problem:**
- If the TTS produces incorrect pitch accent, the "expected" pattern will also be incorrect
- OpenAI TTS has no explicit pitch accent control — it relies on patterns learned during training
- The app compares against what the TTS said, not what's linguistically correct according to standard Japanese

**Example:** For the word 雨 (あめ, "rain"), the correct Tokyo dialect pattern is 頭高型 (HL = High-Low). But if the TTS produces LH instead, the app will show LH as the "expected" pattern.

---

## Future Improvements

1. **Integrate a pitch accent dictionary** — Use accent data from UniDic (available via `fugashi`) or OJAD to display the linguistically correct pitch patterns, independent of TTS output

2. **Pass pitch patterns to TTS** — Feed explicit pitch instructions (e.g., "pronounce with HL pattern") to `gpt-4o-mini-tts` to improve reference accuracy

3. **Hybrid scoring** — Compare user audio against both the TTS reference (for rhythm/timing) and dictionary patterns (for pitch accent correctness)

4. **Word-level accent lookup** — For individual words, look up the correct accent pattern and display it alongside the TTS-extracted pattern as a "ground truth" reference

---

## Tips for Better Results

1. Record in a quiet environment
2. Speak at natural volume
3. Listen to the reference multiple times before recording
4. Focus on mora timing - each mora should be roughly equal length
5. Pay attention to pitch patterns for individual words

**Note:** The pitch pattern feedback compares your pronunciation to the TTS reference, which may not always reflect standard dictionary patterns.

---

## References

- Dixit, S., Heller, L. M., & Donahue, C. (2024). [Vision Language Models Are Few-Shot Audio Spectrogram Classifiers](https://arxiv.org/abs/2411.12058). *arXiv preprint arXiv:2411.12058*. — Inspiration for using vision models to analyze spectrograms.
- [OpenAI TTS Documentation](https://platform.openai.com/docs/guides/text-to-speech)
- [Librosa Documentation](https://librosa.org/doc/latest/)
- [Deepgram Documentation](https://developers.deepgram.com/)

## License

MIT License
