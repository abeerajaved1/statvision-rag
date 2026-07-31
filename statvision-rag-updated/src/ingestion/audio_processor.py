"""Audio/video transcription with robust format handling.

Handles:
- WhatsApp voice notes (Opus/OGG disguised as MP3)
- MP4 videos with audio-only streams
- Corrupted/truncated files
- Any language auto-detection
- No FFmpeg required (uses pydub + soundfile + librosa)
"""

import logging
import tempfile
import os
import shutil
from pathlib import Path
from typing import Optional

from src.config import Config

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Transcribes audio/video with multiple fallback strategies."""

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or Config.WHISPER_MODEL
        self.device = device or Config.WHISPER_DEVICE
        self._model = None

    def _load_model(self):
        """Lazy load faster-whisper model."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise ImportError(
                    "faster-whisper not installed. Run: pip install faster-whisper"
                )
            logger.info("Loading faster-whisper model: %s", self.model_name)
            # Use float32 instead of int8 for better compatibility
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="float32"  # More compatible than int8
            )
        return self._model

    def _convert_to_standard_wav(self, audio_path: Path) -> Optional[Path]:
        """Convert any audio/video to standard 16kHz mono WAV.

        This fixes:
        - WhatsApp Opus/OGG files renamed as MP3
        - MP4 containers with weird codecs
        - Any format faster-whisper can't read directly
        """
        audio_path = Path(audio_path)

        # Strategy 1: Try pydub (pure Python, handles many formats)
        try:
            from pydub import AudioSegment

            logger.info("Converting %s using pydub...", audio_path.name)
            audio = AudioSegment.from_file(str(audio_path))

            # Convert to standard format: 16kHz, mono, 16-bit
            audio = audio.set_frame_rate(16000).set_channels(1)

            wav_path = Path(tempfile.gettempdir()) / f"converted_{audio_path.stem}.wav"
            audio.export(str(wav_path), format="wav")

            if wav_path.exists() and wav_path.stat().st_size > 1024:
                logger.info("pydub conversion successful: %s", wav_path)
                return wav_path
            else:
                wav_path.unlink(missing_ok=True)

        except Exception as e:
            logger.warning("pydub conversion failed: %s", e)

        # Strategy 2: Try soundfile + librosa (for exotic formats)
        try:
            import soundfile as sf
            import numpy as np

            logger.info("Converting %s using soundfile...", audio_path.name)
            data, samplerate = sf.read(str(audio_path))

            # Convert to mono if stereo
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)

            # Resample to 16kHz if needed
            if samplerate != 16000:
                import librosa
                data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)

            wav_path = Path(tempfile.gettempdir()) / f"converted_{audio_path.stem}.wav"
            sf.write(str(wav_path), data, 16000)

            if wav_path.exists() and wav_path.stat().st_size > 1024:
                logger.info("soundfile conversion successful: %s", wav_path)
                return wav_path
            else:
                wav_path.unlink(missing_ok=True)

        except Exception as e:
            logger.warning("soundfile conversion failed: %s", e)

        return None

    def _extract_audio_from_video(self, video_path: Path) -> Optional[Path]:
        """Extract audio stream from video file."""
        video_path = Path(video_path)

        # Try pydub first (it can often extract audio from MP4)
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(video_path), format="mp4")

            wav_path = Path(tempfile.gettempdir()) / f"extracted_{video_path.stem}.wav"
            audio.set_frame_rate(16000).set_channels(1).export(
                str(wav_path), format="wav"
            )

            if wav_path.exists() and wav_path.stat().st_size > 1024:
                return wav_path
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass

        # Fallback to general conversion
        return self._convert_to_standard_wav(video_path)

    def transcribe(self, audio_path: Path) -> Optional[str]:
        """Transcribe any audio or video file.

        Flow:
        1. Convert to standard WAV (handles all format weirdness)
        2. Transcribe with faster-whisper
        3. Return text with language info
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"File not found: {audio_path}")

        file_size = audio_path.stat().st_size
        logger.info("Processing: %s (%.1f KB)", audio_path.name, file_size / 1024)

        # Check if file is suspiciously small (likely corrupted)
        if file_size < 1024:
            logger.warning("File too small (<1KB), likely corrupted: %s", audio_path.name)
            return None

        # Determine if video or audio
        is_video = audio_path.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv', '.webm']

        # Step 1: Convert to standard WAV
        if is_video:
            logger.info("Video detected, extracting audio...")
            wav_path = self._extract_audio_from_video(audio_path)
        else:
            logger.info("Audio detected, converting to standard format...")
            wav_path = self._convert_to_standard_wav(audio_path)

        if not wav_path or not wav_path.exists():
            logger.error("Could not convert %s to WAV. File format not supported.", audio_path.name)
            return None

        # Verify converted file
        converted_size = wav_path.stat().st_size
        logger.info("Converted WAV: %.1f KB", converted_size / 1024)

        if converted_size < 2048:  # Less than 2KB of audio data
            logger.warning("Converted audio too short, likely silent or corrupted")
            wav_path.unlink(missing_ok=True)
            return None

        # Step 2: Transcribe with faster-whisper
        try:
            model = self._load_model()
            logger.info("Transcribing WAV: %s", wav_path.name)

            segments, info = model.transcribe(
                str(wav_path),
                beam_size=5,
                vad_filter=True,  # Voice Activity Detection - skips silence
                vad_parameters=dict(min_silence_duration_ms=500)
            )

            # Collect segments
            texts = []
            for segment in segments:
                texts.append(segment.text)
                logger.debug("Segment [%.2f-%.2f]: %s", segment.start, segment.end, segment.text[:50])

            full_text = " ".join(texts).strip()

            # Cleanup temp file
            wav_path.unlink(missing_ok=True)

            if not full_text:
                logger.warning("No speech detected in %s (language detected: %s)", 
                             audio_path.name, info.language)
                return None

            logger.info("SUCCESS: %d chars, language=%s, segments=%d", 
                       len(full_text), info.language, len(texts))
            return f"[Audio in {info.language}]: {full_text}"

        except Exception as e:
            logger.error("Transcription failed: %s", e)
            wav_path.unlink(missing_ok=True)
            raise

    def transcribe_with_timestamps(self, audio_path: Path) -> Optional[list]:
        """Transcribe with timestamps."""
        audio_path = Path(audio_path)

        # Convert first
        wav_path = self._convert_to_standard_wav(audio_path)
        if not wav_path:
            return None

        try:
            model = self._load_model()
            segments, info = model.transcribe(str(wav_path), beam_size=5)
            result = [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segments
            ]
            wav_path.unlink(missing_ok=True)
            return result
        except Exception:
            wav_path.unlink(missing_ok=True)
            return None