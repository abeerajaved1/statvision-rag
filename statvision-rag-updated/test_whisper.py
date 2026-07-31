"""Test if Whisper + FFmpeg are working properly."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import shutil
import os

print("=" * 60)
print("WHISPER + FFMPEG DIAGNOSTIC")
print("=" * 60)

# 1. Check FFmpeg
print("\n1. CHECKING FFMPEG...")
ffmpeg_path = shutil.which("ffmpeg")
print(f"   shutil.which('ffmpeg'): {ffmpeg_path}")

if ffmpeg_path:
    print(f"   ✅ FFmpeg found: {ffmpeg_path}")
    # Test FFmpeg version
    import subprocess
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10)
        print(f"   ✅ FFmpeg works: {result.stdout[:50]}...")
    except Exception as e:
        print(f"   ❌ FFmpeg error: {e}")
else:
    print("   ❌ FFmpeg NOT in PATH")
    # Check .env
    env_path = os.getenv("FFMPEG_PATH")
    print(f"   FFMPEG_PATH env: {env_path}")
    if env_path and Path(env_path).exists():
        print(f"   📁 Folder exists: {env_path}")
        ffmpeg_exe = Path(env_path) / "ffmpeg.exe"
        print(f"   📄 ffmpeg.exe exists: {ffmpeg_exe.exists()}")
        if ffmpeg_exe.exists():
            os.environ["PATH"] = str(Path(env_path)) + os.pathsep + os.environ.get("PATH", "")
            print("   ✅ Added to PATH for this session")

# 2. Check audio files
print("\n2. CHECKING AUDIO FILES...")
raw_dir = Path("data/raw")
audio_files = list(raw_dir.glob("*.mp3")) + list(raw_dir.glob("*.mp4")) + list(raw_dir.glob("*.wav"))
print(f"   Found {len(audio_files)} audio/video files:")
for f in audio_files:
    size = f.stat().st_size / 1024
    print(f"   - {f.name} ({size:.1f} KB)")

# 3. Test Whisper directly
print("\n3. TESTING WHISPER...")
try:
    import whisper
    print("   ✅ whisper module imported")
    
    print("   Loading model (this may take a minute)...")
    model = whisper.load_model("base")
    print("   ✅ Model loaded")
    
    if audio_files:
        test_file = audio_files[0]
        print(f"\n   Transcribing: {test_file.name}")
        print("   (This may take 30-60 seconds)...")
        
        result = model.transcribe(str(test_file), verbose=True, fp16=False)
        
        print(f"\n   ✅ Transcription complete!")
        print(f"   Detected language: {result.get('language', 'unknown')}")
        print(f"   Text length: {len(result.get('text', ''))}")
        print(f"   Segments: {len(result.get('segments', []))}")
        print(f"\n   FIRST 200 CHARS:")
        print(f"   {result.get('text', '')[:200]}")
    else:
        print("   ⚠️ No audio files to test")
        
except Exception as e:
    print(f"\n   ❌ ERROR: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)