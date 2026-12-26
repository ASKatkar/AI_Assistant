"""Offline local speech-to-text (faster-whisper) and neural TTS (piper-tts)."""

from __future__ import annotations

import io
import re
import tempfile
import wave
from pathlib import Path

from assistant.config import VoiceConfig


class VoiceUnavailableError(RuntimeError):
    """Raised when local voice dependencies or model files are unavailable."""


def clean_text_for_speech(text: str, max_chars: int = 700) -> str:
    """Strip markdown formatting and URLs so TTS sounds natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", text)
    cleaned = re.sub(r"\[([^\]]+)\]\(https?://[^\s)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.M)
    cleaned = cleaned.replace("**", "").replace("*", "").replace("`", "")
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_chars].strip()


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


class LocalVoiceSynthesizer:
    """Lazy-loading CPU wrapper around piper-tts for crisp offline spoken output."""

    def __init__(self, config: VoiceConfig, voices_dir: str | Path) -> None:
        self.config = config
        self.voices_dir = Path(voices_dir)
        self._voice = None

    def _resolve_model_path(self) -> Path:
        voice_name = self.config.tts_voice.strip()
        if not voice_name:
            raise VoiceUnavailableError("voice.tts_voice is not configured.")
        direct = Path(voice_name)
        if direct.is_file():
            return direct
        candidate = self.voices_dir / f"{voice_name}.onnx"
        if candidate.is_file():
            return candidate
        raise VoiceUnavailableError(
            f"Piper voice model '{voice_name}.onnx' not found in {self.voices_dir}. "
            f"Download it with: python -m piper_tts.download_voices --download-dir {self.voices_dir} {voice_name}"
        )

    def is_ready(self) -> bool:
        if not self.config.tts_enabled:
            return False
        try:
            self._resolve_model_path()
            import piper_tts  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_voice(self):
        if not self.config.tts_enabled:
            raise VoiceUnavailableError("Piper TTS is disabled in config.yaml.")
        if self._voice is not None:
            return self._voice

        model_path = self._resolve_model_path()
        try:
            from piper_tts import PiperVoice
        except ImportError as exc:
            raise VoiceUnavailableError(
                "piper-tts is not installed. Run: pip install piper-tts"
            ) from exc

        try:
            self._voice = PiperVoice.load(model_path, use_cuda=False)
            return self._voice
        except Exception as exc:
            raise VoiceUnavailableError(f"Failed to load Piper voice '{model_path}': {exc}") from exc

    def synthesize_wav_bytes(self, text: str) -> bytes:
        spoken = clean_text_for_speech(text)
        if not spoken:
            raise ValueError("Nothing speakable after cleaning text.")

        voice = self._ensure_voice()
        buf = io.BytesIO()
        syn_config = None
        if self.config.tts_length_scale != 1.0:
            try:
                from piper_tts import SynthesisConfig

                syn_config = SynthesisConfig(length_scale=self.config.tts_length_scale)
            except Exception:
                syn_config = None

        with wave.open(buf, "wb") as wav_file:
            voice.synthesize_wav(spoken, wav_file, syn_config=syn_config)
        return buf.getvalue()
