# 🎌 Japanese Pronunciation Trainer

AI-powered Japanese pronunciation practice using spectrogram analysis and GPT-5-mini.

## ✨ Key Features

- **TTS Reference Audio**: Generate native-quality pronunciation for ANY word using OpenAI's `gpt-4o-mini-tts`
- **Pitch Accent Training**: Practice the 4 pitch patterns (平板, 頭高, 中高, 尾高) with guided instructions
- **Visual Feedback**: Side-by-side spectrogram and pitch contour comparison
- **AI Analysis**: GPT-5-mini vision analyzes your spectrograms and provides pedagogical feedback
- **No Corpus Required**: Everything generated on-demand, no 2.7GB download!

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key
export OPENAI_API_KEY="your-key"

# Run the app
cd app
streamlit run main_tts.py
```

## 📁 Project Structure

```
app/
├── main_tts.py         # Streamlit app ← START HERE
├── tts_generator.py    # OpenAI TTS integration
├── spectrogram.py      # Mel-spectrogram generation
├── alignment.py        # DTW scoring & pitch analysis
├── feedback.py         # GPT-5-mini vision feedback
└── audio_processor.py  # Audio utilities
```

## 🎯 How It Works

### 1. Reference Generation (TTS)

```python
from openai import OpenAI

client = OpenAI()

response = client.audio.speech.create(
    model="gpt-4o-mini-tts",
    voice="nova",
    input="雨",  # Japanese word
    instructions="""
        You are a Japanese pronunciation teacher.
        The word '雨' uses 頭高型 (atamadaka) pitch accent.
        Start HIGH on the first mora, then DROP and stay low.
        Speak clearly for language learners.
    """,
    response_format="wav"
)
```

### 2. Spectrogram Comparison

```python
import librosa

# Generate mel-spectrograms
ref_spec = librosa.feature.melspectrogram(y=ref_audio, sr=22050)
user_spec = librosa.feature.melspectrogram(y=user_audio, sr=22050)

# Compare using DTW
D, wp = librosa.sequence.dtw(user_mfcc, ref_mfcc, metric='cosine')
similarity = 100 - (D[-1,-1] / len(wp)) * 15
```

### 3. AI Feedback (GPT-5-mini Vision)

```python
# Uses OpenAI Responses API
response = client.responses.create(
    model="gpt-5-mini",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_image", "image_url": f"data:image/png;base64,{spectrogram_b64}"},
            {"type": "input_text", "text": "Analyze this pronunciation..."}
        ]
    }],
    reasoning={"effort": "none"},
    max_output_tokens=1024
)
```

## 🗣️ Supported Pitch Patterns

| Pattern | Japanese | Description | Example |
|---------|----------|-------------|---------|
| Heiban | 平板 | Flat (LHH...) | 花 (はな) |
| Atamadaka | 頭高 | Head-high (HL...) | 雨 (あめ) |
| Nakadaka | 中高 | Mid-high (LHL) | 先生 (せんせい) |
| Odaka | 尾高 | Tail-high (LH↓) | 川 (かわ) |

## 🎤 TTS Voices

Best voices for Japanese:
- **nova** - Clear, friendly (recommended)
- **coral** - Warm, natural
- **sage** - Calm, precise
- **shimmer** - Expressive

## 📊 Scoring Metrics

1. **Similarity Score** (DTW): How closely your audio matches the reference
2. **Timing Score**: Are your morae equal length? (Japanese rhythm)
3. **Pitch Score**: Does your pitch contour match the expected pattern?

## 🔧 API Requirements

- **OpenAI API Key** with access to:
  - `gpt-4o-mini-tts` (TTS generation)
  - `gpt-5-mini` (Vision analysis)

## 💡 Tips for Better Results

1. **Record in a quiet environment**
2. **Speak at natural volume** (not too loud/soft)
3. **Practice the pitch pattern** before recording
4. **Listen to the reference multiple times**
5. **Focus on mora timing** - each mora should be equal length

## 📖 References

- [OpenAI TTS Documentation](https://platform.openai.com/docs/guides/text-to-speech)
- [OpenAI GPT-5 Guide](https://platform.openai.com/docs/models/gpt-5-mini)
- [OJAD - Online Japanese Accent Dictionary](http://www.gavo.t.u-tokyo.ac.jp/ojad/)
- [Librosa Documentation](https://librosa.org/doc/latest/)

## 📝 License

MIT License
