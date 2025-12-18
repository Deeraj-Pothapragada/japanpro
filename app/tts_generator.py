"""
TTS-based Reference Audio Generator

Uses OpenAI's gpt-4o-mini-tts to generate native-quality Japanese pronunciation
on demand. No corpus needed!

Benefits over corpus approach:
- Generate ANY word instantly
- No 2.7GB download
- Consistent voice quality
- Can add pronunciation instructions
- Handles pitch accent naturally
"""

import io
import hashlib
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from openai import OpenAI
import soundfile as sf
import librosa


class TTSAudioGenerator:
    """
    Generate Japanese reference audio using OpenAI TTS.
    
    Caches generated audio to avoid redundant API calls.
    """
    
    # Available voices (some work better for Japanese)
    VOICES = {
        'coral': 'Female, warm tone',
        'sage': 'Female, calm and clear',
        'nova': 'Female, friendly',
        'alloy': 'Neutral, balanced',
        'shimmer': 'Female, expressive',
        'echo': 'Male, clear',
        'fable': 'Male, storyteller',
        'onyx': 'Male, deep',
        'ash': 'Male, conversational',
        'ballad': 'Female, soft',
        'verse': 'Female, dynamic'
    }
    
    # Recommended voices for Japanese pronunciation training
    JAPANESE_VOICES = ['nova', 'coral', 'sage', 'shimmer']
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 cache_dir: Optional[str] = None,
                 default_voice: str = 'nova'):
        """
        Initialize TTS generator.
        
        Args:
            api_key: OpenAI API key (uses env var if not provided)
            cache_dir: Directory to cache generated audio
            default_voice: Default voice to use
        """
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.default_voice = default_voice
        
        # Set up cache directory
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(__file__).parent.parent / "cache" / "tts"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_reference(self,
                           text: str,
                           voice: Optional[str] = None,
                           style: str = "clear",
                           use_cache: bool = True,
                           sr: int = 22050) -> Tuple[np.ndarray, int]:
        """
        Generate reference pronunciation audio.
        
        Args:
            text: Japanese text to speak
            voice: Voice to use (default: nova)
            style: Pronunciation style ('clear', 'slow', 'natural')
            use_cache: Whether to use cached audio if available
            sr: Target sample rate
            
        Returns:
            Tuple of (audio array, sample rate)
        """
        voice = voice or self.default_voice
        
        # Check cache first
        if use_cache:
            cached = self._get_from_cache(text, voice, style)
            if cached is not None:
                # Resample if needed
                if sr != 24000:  # OpenAI outputs 24kHz
                    cached = librosa.resample(cached, orig_sr=24000, target_sr=sr)
                return cached, sr
        
        # Build instructions based on style
        instructions = self._build_instructions(style)
        
        # Generate audio via API
        response = self.client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,
            input=text,
            instructions=instructions,
            response_format="wav"
        )
        
        # Convert response to numpy array
        audio_bytes = response.content
        audio_io = io.BytesIO(audio_bytes)
        audio, orig_sr = sf.read(audio_io)
        
        # Cache the audio
        if use_cache:
            self._save_to_cache(text, voice, style, audio, orig_sr)
        
        # Resample if needed
        if sr != orig_sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        
        return audio.astype(np.float32), sr
    
    def _build_instructions(self, style: str) -> str:
        """Build TTS instructions for Japanese pronunciation."""
        
        base_instruction = (
            "You are a professional Japanese language teacher. "
            "Speak in standard Tokyo Japanese (標準語). "
            "Use correct pitch accent patterns. "
        )
        
        style_instructions = {
            'clear': (
                "Speak clearly and distinctly, as if teaching pronunciation to a student. "
                "Enunciate each mora (syllable) clearly. "
                "Use natural but slightly emphasized intonation."
            ),
            'slow': (
                "Speak slowly and deliberately, pausing briefly between words. "
                "Over-enunciate each mora for clarity. "
                "This is for beginner language learners."
            ),
            'natural': (
                "Speak at a natural conversational pace. "
                "Use natural rhythm and intonation as a native speaker would. "
                "Don't over-emphasize."
            ),
            'pitch_focus': (
                "Speak clearly with strong emphasis on pitch accent patterns. "
                "Make the high and low pitch distinctions very clear. "
                "Slightly exaggerate the pitch contour for learning purposes."
            )
        }
        
        return base_instruction + style_instructions.get(style, style_instructions['clear'])
    
    def _get_cache_key(self, text: str, voice: str, style: str) -> str:
        """Generate cache key for audio."""
        key_string = f"{text}|{voice}|{style}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_from_cache(self, text: str, voice: str, style: str) -> Optional[np.ndarray]:
        """Get audio from cache if available."""
        cache_key = self._get_cache_key(text, voice, style)
        cache_path = self.cache_dir / f"{cache_key}.wav"
        
        if cache_path.exists():
            audio, _ = librosa.load(str(cache_path), sr=None)
            return audio
        
        return None
    
    def _save_to_cache(self, text: str, voice: str, style: str, 
                       audio: np.ndarray, sr: int):
        """Save audio to cache."""
        cache_key = self._get_cache_key(text, voice, style)
        cache_path = self.cache_dir / f"{cache_key}.wav"
        sf.write(str(cache_path), audio, sr)
    
    def clear_cache(self):
        """Clear all cached audio."""
        for f in self.cache_dir.glob("*.wav"):
            f.unlink()
    
    def generate_with_pitch_instruction(self,
                                        text: str,
                                        pitch_pattern: str,
                                        voice: Optional[str] = None,
                                        sr: int = 22050) -> Tuple[np.ndarray, int]:
        """
        Generate audio with explicit pitch pattern instruction.
        
        Args:
            text: Japanese text
            pitch_pattern: 'heiban', 'atamadaka', 'nakadaka', 'odaka'
            voice: Voice to use
            sr: Target sample rate
            
        Returns:
            Tuple of (audio array, sample rate)
        """
        voice = voice or self.default_voice
        
        # Build pitch-specific instructions
        pitch_instructions = {
            'heiban': (
                f"The word '{text}' uses 平板型 (heiban/flat) pitch accent. "
                "Start low on the first mora, then rise and stay relatively flat. "
                "No drop within the word."
            ),
            'atamadaka': (
                f"The word '{text}' uses 頭高型 (atamadaka/head-high) pitch accent. "
                "Start HIGH on the first mora, then DROP and stay low. "
                "Emphasize this high-to-low pattern clearly."
            ),
            'nakadaka': (
                f"The word '{text}' uses 中高型 (nakadaka/middle-high) pitch accent. "
                "Start low, rise to high in the middle, then drop. "
                "Make the rise and fall clearly audible."
            ),
            'odaka': (
                f"The word '{text}' uses 尾高型 (odaka/tail-high) pitch accent. "
                "Start low, rise, and stay high. "
                "The pitch would drop on a following particle."
            )
        }
        
        base = (
            "You are a Japanese pronunciation teacher. "
            "Speak in clear, standard Tokyo Japanese. "
        )
        
        instruction = base + pitch_instructions.get(pitch_pattern, "")
        
        response = self.client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,
            input=text,
            instructions=instruction,
            response_format="wav"
        )
        
        audio_bytes = response.content
        audio_io = io.BytesIO(audio_bytes)
        audio, orig_sr = sf.read(audio_io)
        
        if sr != orig_sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        
        return audio.astype(np.float32), sr


# ============================================================================
# Convenience functions for the app
# ============================================================================

_generator: Optional[TTSAudioGenerator] = None


def get_generator(api_key: Optional[str] = None) -> TTSAudioGenerator:
    """Get or create the TTS generator."""
    global _generator
    if _generator is None:
        _generator = TTSAudioGenerator(api_key=api_key)
    return _generator


def generate_reference_audio(text: str,
                             style: str = "clear",
                             voice: str = "nova",
                             api_key: Optional[str] = None,
                             sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Generate reference pronunciation audio for Japanese text.
    
    Args:
        text: Japanese text to speak
        style: 'clear', 'slow', 'natural', or 'pitch_focus'
        voice: OpenAI voice name
        api_key: OpenAI API key
        sr: Target sample rate
        
    Returns:
        Tuple of (audio array, sample rate)
    """
    gen = get_generator(api_key)
    return gen.generate_reference(text, voice=voice, style=style, sr=sr)


def generate_with_pitch(text: str,
                        pitch_pattern: str,
                        voice: str = "nova",
                        api_key: Optional[str] = None,
                        sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Generate audio with explicit pitch pattern.
    
    Args:
        text: Japanese text
        pitch_pattern: 'heiban', 'atamadaka', 'nakadaka', 'odaka'
        voice: OpenAI voice name
        api_key: OpenAI API key
        sr: Target sample rate
        
    Returns:
        Tuple of (audio array, sample rate)
    """
    gen = get_generator(api_key)
    return gen.generate_with_pitch_instruction(text, pitch_pattern, voice, sr)


# ============================================================================
# Test/Demo
# ============================================================================

if __name__ == "__main__":
    import os
    
    # Quick test
    print("Testing TTS Audio Generator...")
    
    gen = TTSAudioGenerator()
    
    # Test words
    test_words = [
        ("雨", "atamadaka"),   # rain - HL
        ("飴", "heiban"),      # candy - LH
        ("日本語", "heiban"),  # Japanese - LHHH
    ]
    
    for word, pattern in test_words:
        print(f"\nGenerating: {word} ({pattern})")
        
        try:
            audio, sr = gen.generate_with_pitch_instruction(word, pattern)
            print(f"  ✓ Generated {len(audio)/sr:.2f}s of audio")
            
            # Save for testing
            output_path = f"test_{word}.wav"
            sf.write(output_path, audio, sr)
            print(f"  ✓ Saved to {output_path}")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
