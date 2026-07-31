"""Test if the audio file is valid and contains speech."""
from pathlib import Path

audio_path = Path("data/raw/WhatsApp Ptt 2026-07-04 at 3.39.11 PM.mp3")

if not audio_path.exists():
    print("❌ File not found!")
    exit()

size = audio_path.stat().st_size
print(f"File size: {size} bytes ({size/1024:.1f} KB)")

# Try to read with pydub (pure Python, no FFmpeg needed for basic info)
try:
    from pydub import AudioSegment
    audio = AudioSegment.from_file(str(audio_path))
    print(f"✅ Valid audio file!")
    print(f"Duration: {len(audio)/1000:.1f} seconds")
    print(f"Channels: {audio.channels}")
    print(f"Sample rate: {audio.frame_rate} Hz")
    print(f"Bitrate: {audio.frame_width * 8 * audio.frame_rate} bits/sec")
    
    # Check if silent
    loudness = audio.dBFS
    print(f"Loudness: {loudness:.1f} dBFS")
    if loudness < -60:
        print("⚠️ Audio is very quiet or silent!")
    else:
        print("✅ Audio has sound")
        
except Exception as e:
    print(f"❌ Cannot read audio: {e}")
    print("File may be corrupted or not a real MP3")