"""Download everything voice needs, once (phase V).

    python scripts/setup_voice.py            # Piper voice + Whisper STT model
    python scripts/setup_voice.py --check    # only report what is present

pip installs the voice *libraries* (requirements-voice.txt); the *models* are data
files pip cannot install, so this script fetches them:

  models/piper/en_GB-alan-medium.onnx (+ .onnx.json)  ~60 MB  Piper text-to-speech
  Whisper STT model (STT_MODEL, default small.en, ~460 MB)   into the Hugging Face cache

If Hugging Face is unreachable it falls back to the same British voice ("alan",
low quality) from the Piper GitHub release. Files already present are skipped.
Nothing here changes installed Python packages.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

HF_VOICE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx"
GH_VOICE_TGZ = "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-en-gb-alan-low.tar.gz"


def _env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass


def _fetch(url: str) -> bytes:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        buf = io.BytesIO()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            buf.write(chunk)
            if total:
                print(f"\r  {buf.tell() / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return buf.getvalue()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _piper_voice(check: bool) -> bool:
    from server.voice import _piper_model_path
    found = _piper_model_path()
    if found:
        print(f"[ok]      Piper voice {found}")
        return True
    if check:
        print("[missing] Piper voice in models/piper/")
        return False
    target = Path(os.getenv("PIPER_MODEL", "models/piper/en_GB-alan-medium.onnx"))
    try:
        _write(Path(str(target) + ".json"), _fetch(HF_VOICE + ".json"))
        _write(target, _fetch(HF_VOICE))
        print(f"[ok]      Piper voice {target}")
        return True
    except Exception as e:
        print(f"  Hugging Face download failed ({e}); trying the GitHub release")
    try:
        with tarfile.open(fileobj=io.BytesIO(_fetch(GH_VOICE_TGZ)), mode="r:gz") as tf:
            for m in tf.getmembers():
                if m.name.endswith((".onnx", ".onnx.json")):
                    _write(target.parent / Path(m.name).name, tf.extractfile(m).read())
        found = _piper_model_path()
        print(f"[ok]      Piper voice {found} (lower-quality fallback)")
        return found is not None
    except Exception as e:
        print(f"[failed]  Piper voice: {e}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report what is installed")
    args = ap.parse_args()
    _env()
    ok = True

    # 1. libraries (never installed or upgraded from here)
    for mod, pkg in (("faster_whisper", "faster-whisper"), ("piper", "piper-tts")):
        try:
            __import__(mod)
            print(f"[ok]      {pkg} installed")
        except ImportError:
            ok = False
            print(f"[missing] {pkg}: run  pip install -r requirements-voice.txt")
    if not ok:
        print("\nInstall the voice packages first, then run this again.")
        return 1

    # 2. Piper voice
    ok = _piper_voice(args.check) and ok

    # 3. Whisper model (into the Hugging Face cache; used offline afterwards)
    stt = os.getenv("STT_MODEL", "small.en")
    try:
        from faster_whisper import download_model
        try:
            print(f"[ok]      Whisper '{stt}' at {download_model(stt, local_files_only=True)}")
        except Exception:
            if args.check:
                ok = False
                print(f"[missing] Whisper '{stt}'")
            else:
                print(f"  downloading Whisper '{stt}' (first time only)…")
                print(f"[ok]      Whisper '{stt}' at {download_model(stt)}")
    except Exception as e:
        ok = False
        print(f"[failed]  Whisper '{stt}': {e}")

    # 4. speak a real test sentence
    if ok:
        try:
            from server.voice import PiperTTS
            pcm, sr = PiperTTS().synthesize("Hello, I am Peter.")
            print(f"[ok]      Piper spoke a test sentence ({len(pcm) // 2 / sr:.1f} s at {sr} Hz)")
        except Exception as e:
            ok = False
            print(f"[failed]  Piper test sentence: {e}")

    print("\nVoice is ready. Set VOICE_MODE=on in .env and restart the server." if ok
          else "\nVoice is NOT ready: fix the items above, then run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
