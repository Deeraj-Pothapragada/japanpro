"""
Japanese Pronunciation Trainer - Streamlit App

Record any Japanese sentence, get AI-generated reference pronunciation,
and receive detailed feedback on your pronunciation.
"""

import streamlit as st
import numpy as np
import tempfile
import os
import matplotlib.pyplot as plt
import librosa.display

# Import app modules
from audio_processor import (
    preprocess_audio, load_audio_from_bytes,
    audio_to_wav_bytes
)
from spectrogram import (
    generate_mel_spectrogram, create_comparison_image,
    create_pitch_comparison_plot, extract_pitch_contour
)
from alignment import (
    compute_dtw_alignment, calculate_overall_score
)
from tts_generator import generate_reference_audio
from realtime_transcription import DeepgramTranscriber
from mora_analysis import (
    analyze_mora_pronunciation,
    create_mora_pitch_visualization,
    segment_into_morae
)

# Page config
st.set_page_config(
    page_title="Japanese Pronunciation Trainer",
    page_icon="🎌",
    layout="wide"
)

SAMPLE_RATE = 22050
DEEPGRAM_SAMPLE_RATE = 16000


def init_session():
    """Initialize session state."""
    if 'user_audio' not in st.session_state:
        st.session_state.user_audio = None
    if 'user_audio_bytes' not in st.session_state:
        st.session_state.user_audio_bytes = None
    if 'ref_audio' not in st.session_state:
        st.session_state.ref_audio = None
    if 'transcription' not in st.session_state:
        st.session_state.transcription = ""
    if 'corrected_transcription' not in st.session_state:
        st.session_state.corrected_transcription = ""
    if 'user_spectrogram' not in st.session_state:
        st.session_state.user_spectrogram = None
    if 'ref_spectrogram' not in st.session_state:
        st.session_state.ref_spectrogram = None


def transcribe_audio_realtime(audio_bytes: bytes, api_key: str) -> str:
    """
    Transcribe audio using Deepgram WebSocket.
    Streams the audio and collects the transcript.
    """
    import time
    import io
    import soundfile as sf

    # Load audio and convert to 16kHz mono PCM
    try:
        # Read the audio file
        audio_data, sr = sf.read(io.BytesIO(audio_bytes))
        print(f"[Transcribe] Loaded audio: {len(audio_data)} samples at {sr}Hz")

        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
            print(f"[Transcribe] Converted to mono")

        # Resample to 16kHz if needed
        if sr != DEEPGRAM_SAMPLE_RATE:
            duration = len(audio_data) / sr
            new_length = int(duration * DEEPGRAM_SAMPLE_RATE)
            indices = np.linspace(0, len(audio_data) - 1, new_length)
            audio_data = np.interp(indices, np.arange(len(audio_data)), audio_data)
            print(f"[Transcribe] Resampled to {DEEPGRAM_SAMPLE_RATE}Hz: {len(audio_data)} samples")

        # Normalize audio
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = audio_data / max_val
        print(f"[Transcribe] Audio max amplitude: {max_val}")

        # Convert to int16
        audio_data = (audio_data * 32767).astype(np.int16)
        audio_bytes_pcm = audio_data.tobytes()
        print(f"[Transcribe] PCM bytes: {len(audio_bytes_pcm)}")

    except Exception as e:
        raise Exception(f"Failed to process audio: {e}")

    # Create transcriber
    transcriber = DeepgramTranscriber(
        api_key=api_key,
        language='ja',
        sample_rate=DEEPGRAM_SAMPLE_RATE,
        model='nova-3'
    )

    # Collect transcripts - collect ALL transcripts, not just complete ones
    transcripts = []
    final_transcripts = []

    # Track the last interim result as fallback
    last_interim = []

    def on_transcript(text, is_final, is_complete):
        print(f"[Transcribe] Got transcript: '{text}' (final={is_final}, complete={is_complete})")
        last_interim.clear()
        last_interim.append(text)  # Always keep latest
        if is_final:
            final_transcripts.append(text)
        if is_complete:
            transcripts.append(text)

    transcriber.set_callbacks(on_transcript=on_transcript)

    # Connect
    success, msg = transcriber.connect()
    if not success:
        raise Exception(f"Failed to connect to Deepgram: {msg}")

    print(f"[Transcribe] Connected, sending {len(audio_bytes_pcm)} bytes of audio...")

    # Send audio in chunks (simulate streaming)
    chunk_size = DEEPGRAM_SAMPLE_RATE * 2  # 1 second of audio (16-bit = 2 bytes per sample)
    chunks_sent = 0
    for i in range(0, len(audio_bytes_pcm), chunk_size):
        chunk = audio_bytes_pcm[i:i + chunk_size]
        transcriber.send_audio(chunk)
        chunks_sent += 1
        time.sleep(0.05)  # Small delay between chunks

    print(f"[Transcribe] Sent {chunks_sent} chunks")

    # Send CloseStream to signal end of audio and get final results
    import json
    if transcriber.ws and transcriber.ws.sock and transcriber.ws.sock.connected:
        print("[Transcribe] Sending CloseStream signal...")
        transcriber.ws.send(json.dumps({"type": "CloseStream"}))

    # Wait for final results
    print("[Transcribe] Waiting for final results...")
    time.sleep(2.0)

    # Now disconnect
    transcriber.disconnect()

    print(f"[Transcribe] Final transcripts: {final_transcripts}")
    print(f"[Transcribe] Complete transcripts: {transcripts}")
    print(f"[Transcribe] Last interim: {last_interim}")

    # Return combined transcript - prefer complete, then final, then last interim
    if transcripts:
        return ' '.join(transcripts)
    elif final_transcripts:
        return ' '.join(final_transcripts)
    elif last_interim:
        return last_interim[0]
    else:
        return ''


def main():
    init_session()

    st.title("🎌 Japanese Pronunciation Trainer")
    st.markdown("*Record any Japanese sentence and get AI-powered pronunciation feedback*")

    # Sidebar - Settings
    with st.sidebar:
        st.header("Settings")

        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Required for TTS and AI feedback"
        )

        deepgram_key = st.text_input(
            "Deepgram API Key",
            type="password",
            help="Required for speech-to-text transcription"
        )

        if not openai_key or not deepgram_key:
            st.warning("Enter both API keys to continue")
            st.stop()

        st.markdown("---")

        voice = st.selectbox(
            "TTS Voice",
            ["nova", "coral", "sage", "shimmer"],
            help="Voice for reference audio"
        )

        style = st.selectbox(
            "Speaking Style",
            ["clear", "slow", "natural", "pitch_focus"],
            help="How the reference is spoken"
        )

    # Main content - Two columns
    col1, col2 = st.columns(2)

    # === LEFT COLUMN: User Recording ===
    with col1:
        st.header("🎤 Your Recording")

        # Audio input
        user_audio_input = st.audio_input("Record your pronunciation")

        if user_audio_input:
            # Store the audio bytes
            audio_bytes = user_audio_input.read()
            st.session_state.user_audio_bytes = audio_bytes

            # Process audio
            try:
                user_audio, _ = load_audio_from_bytes(audio_bytes, sr=SAMPLE_RATE)
                user_audio = preprocess_audio(user_audio, SAMPLE_RATE)
                st.session_state.user_audio = user_audio
                # Clear cached spectrogram when new audio is loaded
                st.session_state.user_spectrogram = None

                # Play back the audio
                wav_bytes = audio_to_wav_bytes(user_audio, SAMPLE_RATE)
                st.audio(wav_bytes, format='audio/wav')

                # Transcribe button
                if st.button("📝 Transcribe", type="primary"):
                    with st.spinner("Transcribing with Deepgram..."):
                        try:
                            transcription = transcribe_audio_realtime(
                                audio_bytes,
                                deepgram_key
                            )
                            if transcription:
                                st.session_state.transcription = transcription
                                st.session_state.corrected_transcription = transcription
                                st.success("Transcription complete!")
                            else:
                                st.warning("No speech detected. Try speaking more clearly.")
                        except Exception as e:
                            st.error(f"Transcription error: {e}")

            except Exception as e:
                st.error(f"Error loading audio: {e}")

        # Transcription box (editable)
        if st.session_state.transcription:
            st.markdown("---")
            st.markdown("**Transcription** (edit if needed):")
            corrected = st.text_area(
                "Transcription",
                value=st.session_state.corrected_transcription,
                height=100,
                label_visibility="collapsed"
            )
            st.session_state.corrected_transcription = corrected

    # === RIGHT COLUMN: Reference ===
    with col2:
        st.header("📢 Reference")

        # Generate reference button
        if st.session_state.corrected_transcription:
            if st.button("🔊 Generate Reference", type="primary"):
                with st.spinner("Generating native pronunciation..."):
                    try:
                        ref_audio, sr = generate_reference_audio(
                            st.session_state.corrected_transcription,
                            style=style,
                            voice=voice,
                            api_key=openai_key,
                            sr=SAMPLE_RATE
                        )
                        st.session_state.ref_audio = ref_audio
                        # Clear cached spectrogram when new reference is generated
                        st.session_state.ref_spectrogram = None
                        st.success("Reference generated!")
                    except Exception as e:
                        st.error(f"Error generating reference: {e}")
        else:
            st.info("Record and transcribe your audio first")

        # Show reference audio
        if st.session_state.ref_audio is not None:
            wav_bytes = audio_to_wav_bytes(st.session_state.ref_audio, SAMPLE_RATE)
            st.audio(wav_bytes, format='audio/wav')

    # === SPECTROGRAMS SIDE BY SIDE ===
    # Display both spectrograms at the same vertical position
    if st.session_state.user_audio is not None or st.session_state.ref_audio is not None:
        st.markdown("---")
        spec_col1, spec_col2 = st.columns(2)

        with spec_col1:
            if st.session_state.user_audio is not None:
                # Generate and cache spectrogram
                if st.session_state.user_spectrogram is None:
                    st.session_state.user_spectrogram = generate_mel_spectrogram(
                        st.session_state.user_audio, SAMPLE_RATE
                    )
                fig, ax = plt.subplots(figsize=(8, 3))
                librosa.display.specshow(st.session_state.user_spectrogram, sr=SAMPLE_RATE,
                                        hop_length=512, x_axis='time', y_axis='mel',
                                        ax=ax, cmap='viridis')
                ax.set_title("Your Spectrogram")
                st.pyplot(fig)
                plt.close()

        with spec_col2:
            if st.session_state.ref_audio is not None:
                # Generate and cache spectrogram
                if st.session_state.ref_spectrogram is None:
                    st.session_state.ref_spectrogram = generate_mel_spectrogram(
                        st.session_state.ref_audio, SAMPLE_RATE
                    )
                fig, ax = plt.subplots(figsize=(8, 3))
                librosa.display.specshow(st.session_state.ref_spectrogram, sr=SAMPLE_RATE,
                                         hop_length=512, x_axis='time', y_axis='mel',
                                         ax=ax, cmap='viridis')
                ax.set_title("Reference Spectrogram")
                st.pyplot(fig)
                plt.close()

    # === ANALYSIS SECTION ===
    st.markdown("---")

    if st.button("🔍 Analyze Pronunciation", type="primary", use_container_width=True):
        if st.session_state.ref_audio is None:
            st.warning("Generate reference audio first!")
        elif st.session_state.user_audio is None:
            st.warning("Record your audio first!")
        else:
            analyze_pronunciation(
                st.session_state.user_audio,
                st.session_state.ref_audio,
                st.session_state.corrected_transcription,
                openai_key
            )


def analyze_pronunciation(user_audio, ref_audio, text, openai_key):
    """Run pronunciation analysis and display results."""

    with st.spinner("Analyzing..."):
        # Use cached spectrograms if available
        if st.session_state.user_spectrogram is not None:
            user_spec = st.session_state.user_spectrogram
        else:
            user_spec = generate_mel_spectrogram(user_audio, SAMPLE_RATE)

        if st.session_state.ref_spectrogram is not None:
            ref_spec = st.session_state.ref_spectrogram
        else:
            ref_spec = generate_mel_spectrogram(ref_audio, SAMPLE_RATE)

        # DTW analysis
        dtw_results = compute_dtw_alignment(user_audio, ref_audio, SAMPLE_RATE)

        # Extract pitch contours for informational display
        user_pitch = extract_pitch_contour(user_audio, SAMPLE_RATE)
        ref_pitch = extract_pitch_contour(ref_audio, SAMPLE_RATE)

        # Calculate pitch similarity
        pitch_score = calculate_pitch_similarity(user_pitch, ref_pitch)

        # Mora-level analysis
        mora_results = analyze_mora_pronunciation(user_audio, ref_audio, SAMPLE_RATE, text)

        # Overall score - DTW weighted heavily, mora score lower (TTS pitch may not be accurate)
        mora_score = mora_results['comparison'].get('overall_score', 50.0)
        overall = (dtw_results['similarity_score'] * 0.8) + (mora_score * 0.2)

    # Display results
    st.header("📊 Results")

    # Scores
    cols = st.columns(4)
    cols[0].metric("Overall Score", f"{overall:.0f}/100")
    cols[1].metric("Similarity", f"{dtw_results['similarity_score']:.0f}/100")
    cols[2].metric("Pitch Accent", f"{mora_score:.0f}/100",
                   help="Mora-level pitch pattern accuracy")
    cols[3].metric("Pitch Contour", f"{pitch_score:.0f}/100",
                   help="Overall pitch shape similarity")

    # Show mora breakdown
    if mora_results['morae']:
        morae_display = ' · '.join(mora_results['morae'])
        reading = mora_results.get('reading', '')
        if reading:
            st.markdown(f"**Reading:** {reading}")
        st.markdown(f"**Morae ({mora_results['num_morae']}):** {morae_display}")

        comparison = mora_results['comparison']
        if comparison.get('pattern_match'):
            st.success(f"Pitch pattern matches: {comparison['ref_pattern']}")
        else:
            col1, col2 = st.columns(2)
            col1.markdown(f"**Your pattern:** `{comparison.get('user_pattern', '?')}`")
            col2.markdown(f"**Target pattern:** `{comparison.get('ref_pattern', '?')}`")

            if comparison.get('problem_morae'):
                st.warning(f"Check morae: {', '.join(str(i+1) for i in comparison['problem_morae'])}")

    # Tabs for detailed analysis
    tab1, tab2, tab3, tab4 = st.tabs(["Spectrograms", "Pitch Contour", "Mora Analysis", "AI Feedback"])

    with tab1:
        # Create comparison image
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            comparison_path = f.name
        create_comparison_image(user_spec, ref_spec, SAMPLE_RATE, output_path=comparison_path)
        st.image(comparison_path, caption="Top: Reference | Bottom: Your pronunciation")
        os.unlink(comparison_path)

    with tab2:
        # Pitch comparison
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            pitch_path = f.name
        create_pitch_comparison_plot(user_pitch, ref_pitch, SAMPLE_RATE, output_path=pitch_path)
        st.image(pitch_path, caption="Blue: Reference | Red: You")
        os.unlink(pitch_path)

        st.info("**Note:** Pitch patterns are informational only. The reference is AI-generated based on your transcription.")

    with tab3:
        # Mora-level pitch visualization
        if mora_results['morae']:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                mora_viz_path = f.name

            create_mora_pitch_visualization(
                mora_results['morae'],
                mora_results['user_pitch'],
                mora_results['ref_pitch'],
                output_path=mora_viz_path
            )
            st.image(mora_viz_path, caption="Pitch per mora (Blue: Reference, Red: You)")
            os.unlink(mora_viz_path)

            # Detailed feedback
            st.markdown("### Detailed Feedback")
            st.markdown(mora_results['feedback'])

            # Show individual mora scores
            if mora_results['comparison'].get('mora_scores'):
                st.markdown("### Mora Scores")
                scores = mora_results['comparison']['mora_scores']
                for i, (mora, score) in enumerate(zip(mora_results['morae'], scores)):
                    if score >= 80:
                        st.markdown(f"  {i+1}. **{mora}**: {score:.0f}/100 ✓")
                    elif score >= 50:
                        st.markdown(f"  {i+1}. **{mora}**: {score:.0f}/100 ⚠")
                    else:
                        st.markdown(f"  {i+1}. **{mora}**: {score:.0f}/100 ✗")
        else:
            st.info("No mora analysis available - Japanese text not detected")

        st.caption("Note: Pitch accent patterns are compared against TTS reference, which may not reflect standard dictionary patterns.")

    with tab4:
        # AI Feedback using GPT-5-mini vision
        with st.spinner("Getting AI feedback..."):
            try:
                # Create comparison image for AI
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                    ai_image_path = f.name
                create_comparison_image(user_spec, ref_spec, SAMPLE_RATE, output_path=ai_image_path)

                from feedback import analyze_general_pronunciation

                scores = {
                    'similarity_score': dtw_results['similarity_score'],
                    'pitch_score': pitch_score
                }

                feedback = analyze_general_pronunciation(
                    ai_image_path,
                    text,
                    scores,
                    api_key=openai_key
                )

                st.markdown("### 🤖 AI Analysis")
                st.markdown(feedback)

                os.unlink(ai_image_path)

            except Exception as e:
                st.error(f"AI feedback error: {e}")
                st.info("Quantitative analysis is still available above.")


def calculate_pitch_similarity(user_pitch: dict, ref_pitch: dict) -> float:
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


if __name__ == "__main__":
    main()
