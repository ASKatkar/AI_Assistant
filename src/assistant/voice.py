"""Offline local speech-to-text transcription using faster-whisper."""

from __future__ import annotations

import tempfile
from pathlib import Path

from assistant.config import VoiceConfig


class VoiceUnavailableError(RuntimeError):
    """Raised when local voice transcription dependencies or models are unavailable."""


class LocalVoiceTranscriber:
    """Lazy-loading wrapper around faster-whisper to minimize idle RAM."""

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._model = None

    def _ensure_model(self):
        if not self.config.enabled:
            raise VoiceUnavailableError("Voice transcription is disabled in config.yaml.")
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceUnavailableError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        try:
            self._model = WhisperModel(
                self.config.model,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
            return self._model
        except Exception as exc:
            raise VoiceUnavailableError(
                f"Failed to load Whisper model '{self.config.model}': {exc}"
            ) from exc

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".webm") -> str:
        if not audio_bytes:
            raise ValueError("Empty audio payload received.")
        model = self._ensure_model()

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)
            segments, _info = model.transcribe(
                str(tmp_path),
                language=self.config.language or None,
                vad_filter=True,
                beam_size=1,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            return text.strip()
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
