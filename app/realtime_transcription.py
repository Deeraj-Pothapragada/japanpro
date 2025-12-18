"""
Real-time transcription using Deepgram WebSocket.

Streams audio to Deepgram for live transcription.
"""

import json
import threading
import time
import numpy as np
import websocket
from typing import Callable, Optional


class DeepgramTranscriber:
    """WebSocket-based Deepgram transcriber for real-time audio."""

    def __init__(self, api_key: str, language: str = 'ja', sample_rate: int = 16000, model: str = 'nova-3'):
        self.api_key = api_key
        self.language = language
        self.sample_rate = sample_rate
        self.model = model
        self.ws = None
        self.is_connected = False
        self.is_listening = False

        # Callbacks
        self.on_transcript_callback: Optional[Callable] = None
        self.on_error_callback: Optional[Callable] = None
        self.on_connection_callback: Optional[Callable] = None

        # Keep alive
        self.keep_alive_thread = None
        self.keep_alive_interval = 8

        # Transcript buffering
        self.utterance_buffer = []
        self.current_interim_text = ''
        self.full_transcript = []

        # Threading
        self._ws_thread = None
        self._stop_event = threading.Event()

    def set_callbacks(self, on_transcript=None, on_error=None, on_connection=None):
        """Set callback functions for events."""
        if on_transcript:
            self.on_transcript_callback = on_transcript
        if on_error:
            self.on_error_callback = on_error
        if on_connection:
            self.on_connection_callback = on_connection

    def _build_websocket_url(self) -> str:
        """Build Deepgram WebSocket URL."""
        base_url = "wss://api.deepgram.com/v1/listen"
        params = [
            f"model={self.model}",
            "encoding=linear16",
            f"sample_rate={self.sample_rate}",
            f"language={self.language}",
            "smart_format=true",
            "interim_results=true",
            "endpointing=300"
        ]
        return f"{base_url}?{'&'.join(params)}"

    def _on_open(self, ws):
        """WebSocket opened."""
        print("[Deepgram] WebSocket connected")
        self.is_connected = True
        self._start_keep_alive()
        if self.on_connection_callback:
            self.on_connection_callback(True, "Connected to Deepgram")

    def _on_message(self, ws, message):
        """Handle incoming message."""
        try:
            data = json.loads(message)
            self._process_transcript(data)
        except json.JSONDecodeError as e:
            if self.on_error_callback:
                self.on_error_callback(f"JSON error: {e}")

    def _on_error(self, ws, error):
        """WebSocket error."""
        print(f"[Deepgram] WebSocket error: {error}")
        self.is_connected = False
        if self.on_error_callback:
            self.on_error_callback(f"WebSocket error: {error}")

    def _on_close(self, ws, close_status_code, close_msg):
        """WebSocket closed."""
        print(f"[Deepgram] WebSocket closed: {close_status_code} - {close_msg}")
        self.is_connected = False
        self._stop_keep_alive()
        if self.on_connection_callback:
            self.on_connection_callback(False, f"Disconnected: {close_msg}")

    def _process_transcript(self, data):
        """Process transcript from Deepgram."""
        if not data.get('channel') or not data['channel'].get('alternatives'):
            return

        alternatives = data['channel']['alternatives']
        if not alternatives or not alternatives[0]:
            return

        transcript = alternatives[0].get('transcript', '').strip()
        if not transcript:
            return

        is_final = data.get('is_final', False)
        speech_final = data.get('speech_final', False)

        print(f"[Deepgram] Transcript: '{transcript}' (final={is_final}, speech_final={speech_final})")

        if is_final:
            self.utterance_buffer.append(transcript)

            if speech_final:
                complete_utterance = ' '.join(self.utterance_buffer)
                self.full_transcript.append(complete_utterance)

                if self.on_transcript_callback:
                    self.on_transcript_callback(complete_utterance, is_final=True, is_complete=True)

                self.utterance_buffer = []
            else:
                if self.on_transcript_callback:
                    self.on_transcript_callback(transcript, is_final=True, is_complete=False)
        else:
            self.current_interim_text = transcript
            if self.on_transcript_callback:
                self.on_transcript_callback(transcript, is_final=False, is_complete=False)

    def _start_keep_alive(self):
        """Start keep-alive thread."""
        def keep_alive_worker():
            while self.is_connected and not self._stop_event.is_set():
                try:
                    if self.ws and self.ws.sock and self.ws.sock.connected:
                        self.ws.send(json.dumps({"type": "KeepAlive"}))
                    time.sleep(self.keep_alive_interval)
                except Exception:
                    break

        self.keep_alive_thread = threading.Thread(target=keep_alive_worker, daemon=True)
        self.keep_alive_thread.start()

    def _stop_keep_alive(self):
        """Stop keep-alive."""
        self._stop_event.set()

    def connect(self) -> tuple[bool, str]:
        """Connect to Deepgram WebSocket."""
        if self.is_connected:
            return True, "Already connected"

        try:
            self.utterance_buffer = []
            self.current_interim_text = ''
            self._stop_event.clear()

            url = self._build_websocket_url()
            headers = [f"Authorization: Token {self.api_key}"]

            self.ws = websocket.WebSocketApp(
                url,
                header=headers,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close
            )

            def run_ws():
                self.ws.run_forever()

            self._ws_thread = threading.Thread(target=run_ws, daemon=True)
            self._ws_thread.start()

            # Wait for connection
            timeout = 5.0
            start = time.time()
            while not self.is_connected and (time.time() - start) < timeout:
                time.sleep(0.1)

            if self.is_connected:
                self.is_listening = True
                return True, "Connected"
            else:
                return False, "Connection timeout"

        except Exception as e:
            return False, f"Connection error: {str(e)}"

    def disconnect(self) -> tuple[bool, str]:
        """Disconnect from Deepgram."""
        if not self.is_connected:
            return True, "Not connected"

        try:
            self.is_listening = False

            # Process remaining buffer
            if self.utterance_buffer:
                remaining = ' '.join(self.utterance_buffer).strip()
                if remaining:
                    self.full_transcript.append(remaining)
                    if self.on_transcript_callback:
                        self.on_transcript_callback(remaining, is_final=True, is_complete=True)
                self.utterance_buffer = []

            # Close WebSocket
            if self.ws and self.ws.sock and self.ws.sock.connected:
                self.ws.send(json.dumps({"type": "CloseStream"}))
                self.ws.close()

            self._stop_event.set()
            self.is_connected = False
            return True, "Disconnected"

        except Exception as e:
            self.is_connected = False
            return False, f"Disconnect error: {str(e)}"

    def send_audio(self, audio_data: bytes) -> bool:
        """Send audio data to Deepgram."""
        if not self.is_connected or not self.ws:
            return False

        try:
            if self.ws.sock and self.ws.sock.connected:
                self.ws.send(audio_data, websocket.ABNF.OPCODE_BINARY)
                return True
            return False
        except Exception:
            return False

    def get_full_transcript(self) -> list[str]:
        """Get complete transcript."""
        return self.full_transcript.copy()

    def clear_transcript(self):
        """Clear all transcript data."""
        self.utterance_buffer = []
        self.current_interim_text = ''
        self.full_transcript = []
