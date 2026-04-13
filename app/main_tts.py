"""
Japanese Pronunciation Trainer - Reference Audio Mode
Show less
Students select a sentence, listen to the pre-recorded reference audio,
then record their own pronunciation for analysis.
Text (Japanese, Hiragana, Romaji) and reference audio are loaded from
local files, so no TTS generation or speech-to-text is needed.
"""
import streamlit as st
import numpy as np
import tempfile
import os
import re
import difflib

import matplotlib.pyplot as plt
import librosa.display
import requests
from audio_processor import (
    preprocess_audio, load_audio_from_bytes, load_audio_file,
    audio_to_wav_bytes
)
from spectrogram import (
    generate_mel_spectrogram, create_comparison_image,
    create_pitch_comparison_plot, extract_pitch_contour
)
from alignment import compute_dtw_alignment
from mora_analysis import (
    analyze_mora_pronunciation,
    create_mora_pitch_visualization,
    segment_into_morae
)
from tts_generator import TTSAudioGenerator


st.set_page_config(
    page_title="Japanese Pronunciation Trainer",
    page_icon="🎌",
    layout="wide"
)
SAMPLE_RATE = 22050
def parse_sentence_file(content: str) -> list:
    sentences = []
    for i, line in enumerate(content.splitlines(), 1):
        line = line.strip()
        if line:
            sentences.append({'num': i, 'japanese': line})
    return sentences
def load_reference_audio(japanese_text: str, openai_key: str):
    """
    Generate reference audio via TTS for the given Japanese text.
    Returns (audio_array, sample_rate) or None on failure.
    """
    if not openai_key:
        return None
    try:
        gen = TTSAudioGenerator(api_key=openai_key)
        result = gen.generate_reference(japanese_text)
        if result is not None:
            audio, sr = result
            return preprocess_audio(audio, SAMPLE_RATE), sr
    except Exception as e:
        st.error(f"TTS generation error: {e}")
    return None

def convert_to_hiragana(text: str, api_key: str) -> str:
    """Use OpenAI to convert Japanese text (or a transcript) to hiragana."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": (
            "Convert this Japanese text to hiragana only. "
            "Output only the hiragana with no spaces, or explanation. Use the same punctuation as the original sentence:\n" + text
        )}],
        max_tokens=200
    )
    result = response.choices[0].message.content.strip()
    if not result:
        st.warning(f"convert_to_hiragana returned empty for: {text}")
    return result



def init_session():
    """Initialize Streamlit session state."""
    defaults = {
        'sentences': [],
        'current_idx': 0,
        'user_audio': None,
        'user_audio_bytes': None,
        'ref_audio': None,
        'user_spectrogram': None,
        'ref_spectrogram': None,
   #     'uploaded_audio_files': {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
def calculate_pitch_similarity(user_pitch: dict, ref_pitch: dict) -> float:
    """Calculate pitch contour correlation as a 0-100 score."""
    user_f0 = user_pitch['f0_semitones']
    ref_f0 = ref_pitch['f0_semitones']
    user_clean = user_f0[~np.isnan(user_f0)]
    ref_clean = ref_f0[~np.isnan(ref_f0)]
    if len(user_clean) < 2 or len(ref_clean) < 2:
        return 50.0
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
    correlation = np.corrcoef(user_resampled, ref_resampled)[0, 1]
    if np.isnan(correlation):
        return 50.0
    return max(0.0, min(100.0, (correlation + 1) * 50))
def transcribe_with_deepgram(audio_bytes: bytes, api_key: str) -> str:
    """
    Send audio bytes to Deepgram REST API and return the Japanese transcript.
    Returns empty string on failure.
    """
    url = "https://api.deepgram.com/v1/listen?language=ja&model=nova-3&smart_format=true"
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }
    try:
        resp = requests.post(url, headers=headers, data=audio_bytes, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        transcript = (
            data.get("results", {})
                .get("channels", [{}])[0]
                .get("alternatives", [{}])[0]
                .get("transcript", "")
                .strip()
        )
        return transcript
    except Exception as e:
        st.error(f"Deepgram transcription error: {e}")
        return ""
def levenshtein_distance(a: str, b: str) -> int:
    """Character-level Levenshtein edit distance."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]
def edit_distance_score(transcript: str, expected: str) -> float:
    """
    Convert edit distance between transcript and expected hiragana to 0-100 score.
    Strips spaces before comparison so spacing differences don't penalise.
    """
    t = transcript.replace(" ", "").replace("　", "")
    e = expected.replace(" ", "").replace("　", "")
    if not e:
        return 50.0
    dist = levenshtein_distance(t, e)
    max_len = max(len(t), len(e))
    return max(0.0, 100.0 * (1 - dist / max_len))
def analyze_pronunciation(user_audio, ref_audio, sentence, openai_key, deepgram_key="", user_audio_bytes=None):
    """Run full pronunciation analysis and display results."""
    # Use hiragana directly — no MeCab needed since it's given in the text file
    hiragana = convert_to_hiragana(sentence['japanese'], openai_key)
    japanese = sentence.get('japanese', hiragana)
    with st.spinner("Analyzing..."):
        # Use cached spectrograms if available
        if st.session_state.user_spectrogram is None:
            st.session_state.user_spectrogram = generate_mel_spectrogram(user_audio, SAMPLE_RATE)
        user_spec = st.session_state.user_spectrogram
        if st.session_state.ref_spectrogram is None:
            st.session_state.ref_spectrogram = generate_mel_spectrogram(ref_audio, SAMPLE_RATE)
        ref_spec = st.session_state.ref_spectrogram
        # dtw_results = compute_dtw_alignment(user_audio, ref_audio, SAMPLE_RATE)
        user_pitch = extract_pitch_contour(user_audio, SAMPLE_RATE)
        ref_pitch = extract_pitch_contour(ref_audio, SAMPLE_RATE)
        pitch_score = calculate_pitch_similarity(user_pitch, ref_pitch)
        # Pass hiragana directly so mora_analysis skips MeCab kanji conversion
        mora_results = analyze_mora_pronunciation(user_audio, ref_audio, SAMPLE_RATE, hiragana)
        mora_score = mora_results['comparison'].get('overall_score', 50.0)
        # ── STT edit-distance score ───────────────────────────────────────────
        stt_score = None
        stt_transcript = ""
        if deepgram_key and user_audio_bytes:
            with st.spinner("Transcribing with Deepgram..."):
                stt_transcript = transcribe_with_deepgram(user_audio_bytes, deepgram_key)
            if stt_transcript:
                stt_transcript_hiragana = convert_to_hiragana(stt_transcript, openai_key) if stt_transcript else ""
                stt_score = edit_distance_score(stt_transcript_hiragana, hiragana)


        # Overall: if we have an STT score, weight it heavily as it is the most
        # reliable signal; otherwise fall back to DTW-only.
        # if stt_score is not None:
        #     overall = stt_score * 0.6 + dtw_results['similarity_score'] * 0.25 + mora_score * 0.15
        # else:
        #     overall = dtw_results['similarity_score'] * 0.8 + mora_score * 0.2
    # ── Scores ───────────────────────────────────────────────────────────────
    st.header("Results")
    if stt_score is not None:
        cols = st.columns(1)
        # cols[0].metric("Overall Score", f"{overall:.0f}/100")
        cols[0].metric("Transcription", f"{stt_score:.0f}/100",
                       help="Edit distance between Deepgram transcript and expected hiragana")
        # cols[2].metric("Similarity", f"{dtw_results['similarity_score']:.0f}/100")
        # cols[3].metric("Pitch Accent", f"{mora_score:.0f}/100",
                       # help="Mora-level pitch pattern accuracy")
        # cols[4].metric("Pitch Contour", f"{pitch_score:.0f}/100",
                      # help="Overall pitch shape similarity")
        def _diff_html(got: str, expected: str) -> str:
            got_c = got.replace(" ", "").replace("　", "")
            exp_c = expected.replace(" ", "").replace("　", "")
            matcher = difflib.SequenceMatcher(None, got_c, exp_c)
            got_html, exp_html = [], []
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                g, e = got_c[i1:i2], exp_c[j1:j2]
                if tag == 'equal':
                    got_html.append(f'<span style="color:#6dbf6d">{g}</span>')
                    exp_html.append(f'<span style="color:#6dbf6d">{e}</span>')
                elif tag == 'replace':
                    got_html.append(f'<span style="background:#5c1a1a;color:#ff9999">{g}</span>')
                    exp_html.append(f'<span style="background:#1a3d1a;color:#99ff99">{e}</span>')
                elif tag == 'delete':
                    got_html.append(f'<span style="background:#5c1a1a;color:#ff9999">{g}</span>')
                elif tag == 'insert':
                    exp_html.append(f'<span style="background:#1a3d1a;color:#99ff99">{e}</span>')
            return ''.join(got_html), ''.join(exp_html)

        got_html, exp_html = _diff_html(stt_transcript_hiragana or '', hiragana)
        st.markdown(f"**Deepgram heard:** {got_html or '(nothing)'}", unsafe_allow_html=True)
        st.markdown(f"**Expected:** {exp_html}", unsafe_allow_html=True)
        # cols = st.columns(4)
        # cols[0].metric("Overall Score", f"{overall:.0f}/100")
        # cols[1].metric("Similarity", f"{dtw_results['similarity_score']:.0f}/100")
        # cols[2].metric("Pitch Accent", f"{mora_score:.0f}/100",
        #                help="Mora-level pitch pattern accuracy")
        # cols[3].metric("Pitch Contour", f"{pitch_score:.0f}/100",
        #                help="Overall pitch shape similarity")
    # Mora summary
    if mora_results['morae']:
        morae_display = ' · '.join(mora_results['morae'])
        st.markdown(f"**Morae ({mora_results['num_morae']}):** {morae_display}")
        comparison = mora_results['comparison']
        if comparison.get('pattern_match'):
            st.success(f"Pitch pattern matches: {comparison['ref_pattern']}")
        else:
            c1, c2 = st.columns(2)
            c1.markdown(f"**Your pattern:** `{comparison.get('user_pattern', '?')}`")
            c2.markdown(f"**Target pattern:** `{comparison.get('ref_pattern', '?')}`")
            if comparison.get('problem_morae'):
                st.warning(
                    f"Check morae: {', '.join(str(i + 1) for i in comparison['problem_morae'])}"
                )
    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab2, tab3, tab4, tab_wave = st.tabs(
        ["Pitch Contour", "Mora Analysis", "AI Feedback", "Waveforms"]
    )
    # with tab1:
    #     with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
    #         comparison_path = f.name
    #     try:
    #         create_comparison_image(user_spec, ref_spec, SAMPLE_RATE,
    #                                 output_path=comparison_path)
    #         st.image(comparison_path, caption="Top: Reference | Bottom: Your pronunciation")
    #     finally:
    #         os.unlink(comparison_path)
    with tab2:
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            pitch_path = f.name
        try:
            create_pitch_comparison_plot(user_pitch, ref_pitch, SAMPLE_RATE,
                                         output_path=pitch_path)
            st.image(pitch_path, caption="Blue: Reference | Red: You")
        finally:
            os.unlink(pitch_path)
    with tab3:
        if mora_results['morae']:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                mora_viz_path = f.name
            try:
                create_mora_pitch_visualization(
                    mora_results['morae'],
                    mora_results['user_pitch'],
                    mora_results['ref_pitch'],
                    output_path=mora_viz_path
                )
                st.image(mora_viz_path,
                         caption="Pitch per mora (Blue: Reference, Red: You)")
            finally:
                os.unlink(mora_viz_path)
            st.markdown("### Feedback")
            st.markdown(mora_results['feedback'])
            if mora_results['comparison'].get('mora_scores'):
                st.markdown("### Mora Scores")
                for i, (mora, score) in enumerate(
                    zip(mora_results['morae'], mora_results['comparison']['mora_scores'])
                ):
                    if score >= 80:
                        st.success(f"{i + 1}. **{mora}**: {score:.0f}/100 ✓")
                    elif score >= 50:
                        st.warning(f"{i + 1}. **{mora}**: {score:.0f}/100 ⚠")
                    else:
                        st.error(f"{i + 1}. **{mora}**: {score:.0f}/100 ✗")


        else:
            st.info("No mora analysis available")
    with tab4:
        if not openai_key:
            st.info("Enter an OpenAI API key in the sidebar to enable AI feedback.")
        else:
            with st.spinner("Getting AI feedback..."):
                try:
                    from feedback import analyze_general_pronunciation
                    scores = {
                        'stt_transcript': stt_transcript_hiragana,
                        'expected_text': hiragana,
                        'stt_score': stt_score,
                        'mora_score': mora_score,
                        'user_pattern': mora_results['comparison'].get('user_pattern', ''),
                        'ref_pattern': mora_results['comparison'].get('ref_pattern', ''),
                        'problem_morae': mora_results['comparison'].get('problem_morae', []),
                        'morae': mora_results.get('morae', []),
                    }
                    feedback = analyze_general_pronunciation(
                        japanese, scores, api_key=openai_key
                    )
                    st.markdown("### AI Analysis")
                    st.markdown(feedback)
                except Exception as e:
                    st.error(f"AI feedback error: {e}")



    with tab_wave:
        import numpy as np
        fig, ax = plt.subplots(figsize=(10, 3))
        # Normalize both to [-1, 1] for fair visual comparison
        u = st.session_state.user_audio
        r = st.session_state.ref_audio
        u_norm = u / (np.max(np.abs(u)) + 1e-8)
        r_norm = r / (np.max(np.abs(r)) + 1e-8)
        t_user = np.linspace(0, len(u_norm) / SAMPLE_RATE, len(u_norm))
        t_ref  = np.linspace(0, len(r_norm) / SAMPLE_RATE, len(r_norm))
        ax.plot(t_ref,  r_norm, color='#3498db', alpha=0.7, linewidth=0.8, label='Reference')
        ax.plot(t_user, u_norm, color='#e74c3c', alpha=0.7, linewidth=0.8, label='You')
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc='upper right')
        ax.set_title("Waveform Comparison")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()


def main():
    init_session()
    st.title("Japanese Pronunciation Trainer")
    st.markdown("*Select a sentence, listen to the reference, then record your pronunciation*")
    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")
        openai_key = st.text_input(
            "OpenAI API Key (optional)",
            type="password",
            help="Required for AI Feedback tab only"
        )
        deepgram_key = st.text_input(
            "Deepgram API Key (optional)",
            type="password",
            help="Enables speech-to-text scoring: your speech is transcribed to hiragana and compared to the expected text"
        )
        st.markdown("---")
        st.subheader("Data Sources")

        text_file_upload = st.file_uploader(
            "Upload Sentence Text File",
            type=['txt'],
            help="Structured text file with Japanese, Hiragana, and Romaji"
        )

        text_file_path = st.text_input(
            "Or enter text file path",
            value="sentences.txt",
            help="Path to sentence text file (used if no file uploaded above)"
        )


    # ── Load sentences ────────────────────────────────────────────────────────
    if not st.session_state.sentences:
        content = None
        if text_file_upload is not None:
            content = text_file_upload.read().decode('utf-8')
        elif text_file_path and os.path.exists(text_file_path):
            with open(text_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        if content:
            st.session_state.sentences = parse_sentence_file(content)
    sentences = st.session_state.sentences
    if not sentences:
        st.info("Upload your sentence text file using the sidebar, or enter its path.")
        st.markdown("**Expected format:**")
        st.code(
            "私は漢字がたくさん読めるようになりました。\n"
            "\n"
            "..."
        )
        return
    # ── Sentence selector ─────────────────────────────────────────────────────
    st.markdown("---")
    col_prev, col_select, col_next = st.columns([1, 10, 1])
    with col_select:
        options = [f"{s['num']}. {s.get('japanese', '')}" for s in sentences]
        selected_idx = st.selectbox(
            "Sentence",
            range(len(sentences)),
            format_func=lambda i: options[i],
            index=st.session_state.current_idx,
            label_visibility="collapsed"
        )
    with col_prev:
        if st.button("◀", disabled=(selected_idx == 0), use_container_width=True):
            selected_idx = selected_idx - 1
    with col_next:
        if st.button("▶", disabled=(selected_idx == len(sentences) - 1),
                     use_container_width=True):
            selected_idx = selected_idx + 1
    # Clear cached audio when the sentence changes
    if selected_idx != st.session_state.current_idx:
        st.session_state.current_idx = selected_idx
        st.session_state.user_audio = None
        st.session_state.user_audio_bytes = None
        st.session_state.ref_audio = None
        st.session_state.user_spectrogram = None
        st.session_state.ref_spectrogram = None
        st.rerun()
    sentence = sentences[selected_idx]
    # ── Sentence display ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"### {sentence.get('japanese', '')}")
    st.markdown(f"{convert_to_hiragana(sentence['japanese'], openai_key)}")
    # if sentence.get('hiragana'):
    #     st.markdown(f"**Hiragana:** {sentence['hiragana']}")
    # if sentence.get('romaji'):
    #     st.markdown(f"**Romaji:** {sentence['romaji']}")
    st.markdown("---")
    # ── Reference | Recording columns ─────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Reference")
        # Load reference audio if not already cached
        if st.session_state.ref_audio is None:
            result = load_reference_audio(sentence.get('japanese', ''), openai_key)
            if result is not None:
                st.session_state.ref_audio = result[0]
                st.session_state.ref_spectrogram = None

        if st.session_state.ref_audio is not None:
            wav_bytes = audio_to_wav_bytes(st.session_state.ref_audio, SAMPLE_RATE)
            st.audio(wav_bytes, format='audio/wav')
        else:
            st.warning(
                f"Reference audio not found. "
           #     f"Expected: `{audio_folder}/sent{sentence['num']}.(wav|mp3|...)`"
            )
    with col2:
        st.subheader("Your Recording")
        user_audio_input = st.audio_input("Record your pronunciation")
        if user_audio_input:
            audio_bytes = user_audio_input.read()
            try:
                user_audio, _ = load_audio_from_bytes(audio_bytes, sr=SAMPLE_RATE)
                user_audio = preprocess_audio(user_audio, SAMPLE_RATE)
                st.session_state.user_audio = user_audio
                st.session_state.user_audio_bytes = audio_bytes
                st.session_state.user_spectrogram = None
                wav_bytes = audio_to_wav_bytes(user_audio, SAMPLE_RATE)
                st.audio(wav_bytes, format='audio/wav')
            except Exception as e:
                st.error(f"Error loading audio: {e}")
    # ── Side-by-side spectrogram preview ──────────────────────────────────────
    # if st.session_state.user_audio is not None or st.session_state.ref_audio is not None:
    #     st.markdown("---")
    #     spec_col1, spec_col2 = st.columns(2)
    #     with spec_col1:
    #         if st.session_state.user_audio is not None:
    #             if st.session_state.user_spectrogram is None:
    #                 st.session_state.user_spectrogram = generate_mel_spectrogram(
    #                     st.session_state.user_audio, SAMPLE_RATE
    #                 )
    #             fig, ax = plt.subplots(figsize=(8, 3))
    #             librosa.display.specshow(
    #                 st.session_state.user_spectrogram, sr=SAMPLE_RATE,
    #                 hop_length=512, x_axis='time', y_axis='mel',
    #                 ax=ax, cmap='viridis'
    #             )
    #             ax.set_title("Your Spectrogram")
    #             st.pyplot(fig)
    #             plt.close()
    #     with spec_col2:
    #         if st.session_state.ref_audio is not None:
    #             if st.session_state.ref_spectrogram is None:
    #                 st.session_state.ref_spectrogram = generate_mel_spectrogram(
    #                     st.session_state.ref_audio, SAMPLE_RATE
    #                 )
    #             fig, ax = plt.subplots(figsize=(8, 3))
    #             librosa.display.specshow(
    #                 st.session_state.ref_spectrogram, sr=SAMPLE_RATE,
    #                 hop_length=512, x_axis='time', y_axis='mel',
    #                 ax=ax, cmap='viridis'
    #             )
    #             ax.set_title("Reference Spectrogram")
    #             st.pyplot(fig)
    #             plt.close()
    # ── Analyze button ────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("Analyze Pronunciation", type="primary", use_container_width=True):
        if st.session_state.ref_audio is None:
            st.warning("Reference audio not loaded!")
        elif st.session_state.user_audio is None:
            st.warning("Record your pronunciation first!")
        else:
            analyze_pronunciation(
                st.session_state.user_audio,
                st.session_state.ref_audio,
                sentence,
                openai_key,
                deepgram_key=deepgram_key,
                user_audio_bytes=st.session_state.user_audio_bytes,
            )
if __name__ == "__main__":
    main()
