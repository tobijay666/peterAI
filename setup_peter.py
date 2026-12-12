"""One-command setup for Peter on a fresh machine (Windows, macOS, Linux).

    python setup_peter.py            # core + web console
    python setup_peter.py --voice    # also the voice packages and models (~520 MB more)
    python setup_peter.py --no-input # never ask questions (keys can go into .env later)

What it does, and only once each (safe to run again):
  1. checks Python (3.10+) and creates the virtual environment in .venv
  2. installs Peter's Python packages into it
  3. builds the web console (needs Node.js 18+; it tells you if Node is missing)
  4. creates .env from .env.example with a fresh random JWT_SECRET, and asks for an LLM key
     (or tells you how to use Ollama instead). An existing .env is never overwritten.

Then start Peter with:  python run_peter.py   and open http://localhost:8000
Uses only the Python standard library, so it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
KEYS = [
    ("GROQ_API_KEY", "Groq (free tier, fast) - https://console.groq.com/keys"),
    ("OPENROUTER_API_KEY", "OpenRouter (has free models) - https://openrouter.ai/keys"),
    ("NVIDIA_API_KEY", "NVIDIA NIM - https://build.nvidia.com"),
    ("HF_API_KEY", "Hugging Face - https://huggingface.co/settings/tokens"),
]


def say(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd, cwd: Path = ROOT, shell: bool = False) -> None:
    print("   $", " ".join(map(str, cmd)) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True, shell=shell)


def step_python() -> None:
    if sys.version_info < (3, 10):
        sys.exit(f"Peter needs Python 3.10 or newer; this is {sys.version.split()[0]}. "
                 "Install a newer Python from https://www.python.org/downloads/ and run this again with it.")
    say(f"Python {sys.version.split()[0]} OK")


def step_venv() -> None:
    if venv_python().exists():
        say("Virtual environment .venv already exists")
        return
    say("Creating the virtual environment in .venv")
    venv.EnvBuilder(with_pip=True).create(str(VENV))


def step_packages(voice: bool) -> None:
    say("Installing Python packages (first time: several minutes, ~2 GB with PyTorch)")
    py = str(venv_python())
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    reqs = ["-r", "requirements.txt", "-r", "requirements-web.txt"]
    if voice:
        reqs += ["-r", "requirements-voice.txt"]
    run([py, "-m", "pip", "install", *reqs])
    if voice:
        say("Downloading the voice models (~520 MB)")
        run([py, "scripts/setup_voice.py"])


def step_web() -> bool:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        say("Node.js was not found, so the web console was NOT built.")
        print("   Install Node.js 18+ from https://nodejs.org (LTS), open a new terminal and run this script again.")
        return False
    say("Building the web console")
    web = ROOT / "web"
    win = os.name == "nt"
    run(f'"{npm}" ci --no-audit --no-fund' if win else [npm, "ci", "--no-audit", "--no-fund"], cwd=web, shell=win)
    run(f'"{npm}" run build' if win else [npm, "run", "build"], cwd=web, shell=win)
    return True


def _set(lines: list, key: str, value: str) -> list:
    out, done = [], False
    for line in lines:
        if line.split("=", 1)[0].strip() == key and not line.lstrip().startswith("#"):
            out.append(f"{key}={value}")
            done = True
        else:
            out.append(line)
    if not done:
        out.append(f"{key}={value}")
    return out


def step_env(ask: bool, voice: bool) -> None:
    env = ROOT / ".env"
    if env.exists():
        say(".env already exists - left as it is")
        return
    say("Creating .env")
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    lines = _set(lines, "JWT_SECRET", secrets.token_urlsafe(48))   # signs sign-in tokens; unique per machine
    lines = _set(lines, "EVOLUTION_MODE", "active")
    lines = _set(lines, "ALLOW_SIGNUP", "true")
    lines = _set(lines, "VOICE_MODE", "on" if voice else "off")
    got_key = False
    if ask:
        print("\n   Peter needs a language model: an API key below, or Ollama running on this computer.")
        print("   Press Enter to skip any of them.\n")
        for key, where in KEYS:
            try:
                val = input(f"   {key}  ({where}): ").strip()
            except EOFError:
                val = ""
            if val:
                lines = _set(lines, key, val)
                got_key = True
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("   .env written (it is gitignored: keys and the secret never leave this machine).")
    if not got_key:
        print("   No API key entered. Either add one to .env later, or install Ollama "
              "(https://ollama.com/download) and run:  ollama pull qwen3:8b")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", action="store_true", help="also install voice packages and models (~520 MB)")
    ap.add_argument("--no-input", action="store_true", help="do not ask for API keys")
    ap.add_argument("--skip-packages", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(ROOT)
    try:
        step_python()
        step_venv()
        if not args.skip_packages:
            step_packages(args.voice)
        web_ok = step_web()
        step_env(ask=not args.no_input and sys.stdin.isatty(), voice=args.voice)
    except subprocess.CalledProcessError as e:
        print(f"\nSetup stopped: a command failed ({e.cmd}). Fix the error above and run this script again;"
              " finished steps are skipped.")
        return 1
    say("Done." if web_ok else "Done, except the web console (install Node.js and run this again).")
    print("   Start Peter:   python run_peter.py")
    print("   Then open http://localhost:8000 and choose 'Create an account'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
