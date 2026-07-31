"""Diagnostic script to test audio/video transcription."""
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Test 1: Check dependencies
print("=" * 60)
print("STEP 1: CHECKING DEPENDENCIES")
print("=" * 60)

deps = {
    "faster_whisper": False,
    "pydub": False,
    "soundfile": False,
    "librosa": False,
    "numpy": False,
}

for dep in deps:
    try:
        __import__(dep)
        deps[dep] = True
        print(f"  ✓ {dep}")
    except ImportError:
        print(f"  ✗ {dep} - NOT INSTALLED")

if not deps["faster_whisper"]:
    print("\n❌ CRITICAL: faster-whisper is required. Install it:")
    print("   pip install faster-whisper")
    sys.exit(1)

if not deps["pydub"]:
    print("\n⚠️  WARNING: pydub not installed. Audio conversion may fail.")
    print("   pip install pydub")

# Test 2: Check audio files
print("\n" + "=" * 60)
print("STEP 2: CHECKING AUDIO/VIDEO FILES")
print("=" * 60)

raw_dir = Path("data/raw")
if not raw_dir.exists():
    print("❌ data/raw/ folder not found!")
    sys.exit(1)

files = list(raw_dir.iterdir())
audio_video_files = [f for f in files if f.suffix.lower() in ['.mp3', '.mp4', '.wav', '.m4a', '.ogg', '.mov', '.avi']]

print(f"Found {len(audio_video_files)} audio/video files:")
for f in audio_video_files:
    size_kb = f.stat().st_size / 1024
    print(f"  • {f.name} ({size_kb:.1f} KB)")

if not audio_video_files:
    print("❌ No audio/video files found in data/raw/")
    sys.exit(1)

# Test 3: Try converting a file
print("\n" + "=" * 60)
print("STEP 3: TESTING FILE CONVERSION")
print("=" * 60)

test_file = audio_video_files[0]
print(f"Testing: {test_file.name}")

# Try pydub first
try:
    from pydub import AudioSegment
    print("\nTrying pydub...")
    audio = AudioSegment.from_file(str(test_file))
    print(f"  ✓ pydub loaded file successfully")
    print(f"  • Duration: {len(audio)/1000:.1f} seconds")
    print(f"  • Channels: {audio.channels}")
    print(f"  • Sample rate: {audio.frame_rate} Hz")
    print(f"  • Frame width: {audio.frame_width} bytes")

    # Check loudness
    loudness = audio.dBFS
    print(f"  • Loudness: {loudness:.1f} dBFS")
    if loudness < -60:
        print("  ⚠️  WARNING: Audio is very quiet or silent!")

    # Try conversion
    audio = audio.set_frame_rate(16000).set_channels(1)
    wav_path = Path("test_output.wav")
    audio.export(str(wav_path), format="wav")

    if wav_path.exists():
        wav_size = wav_path.stat().st_size / 1024
        print(f"  ✓ Converted to WAV: {wav_size:.1f} KB")
        wav_path.unlink()
    else:
        print("  ✗ WAV export failed")

except Exception as e:
    print(f"  ✗ pydub failed: {e}")

# Test 4: Try faster-whisper directly
print("\n" + "=" * 60)
print("STEP 4: TESTING FASTER-WHISPER")
print("=" * 60)

try:
    from faster_whisper import WhisperModel
    print("Loading model (base, float32)...")
    model = WhisperModel("base", device="cpu", compute_type="float32")
    print("✓ Model loaded")

    print(f"\nTranscribing: {test_file.name}")
    print("(This may take 1-2 minutes)...")

    segments, info = model.transcribe(
        str(test_file),
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500)
    )

    texts = [seg.text for seg in segments]
    full_text = " ".join(texts).strip()

    print(f"\n✓ Transcription complete!")
    print(f"  • Language: {info.language} (probability: {info.language_probability:.2f})")
    print(f"  • Segments: {len(texts)}")
    print(f"  • Characters: {len(full_text)}")
    print(f"  • Text preview: {full_text[:200]}...")

except Exception as e:
    print(f"\n✗ Transcription failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)