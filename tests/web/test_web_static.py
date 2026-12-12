"""Frontend checks that run without a browser: TS unit tests (voice logic) and source lints."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "web"


def test_web_unit_tests_pass():
    """Q-16 (late frames of an interrupted turn are dropped) and Q-24 (push-to-talk records the whole hold)."""
    if not shutil.which("node") or not (WEB / "node_modules" / "esbuild").exists():
        pytest.skip("node / web dependencies not installed")
    r = subprocess.run(["node", "scripts/run-unit-tests.mjs"], cwd=WEB, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "# fail 0" in r.stdout


def test_no_html_strings_outside_the_two_sanitising_helpers():
    """Q-22: user/model/server text is never put into innerHTML/insertAdjacentHTML/outerHTML."""
    offenders = []
    for f in (WEB / "src").rglob("*.ts"):
        rel = f.relative_to(WEB).as_posix()
        if rel in ("src/ui/dom.ts", "src/ui/markdown.ts"):
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML\(", line):
                offenders.append(f"{rel}:{i}")
    assert offenders == []


def test_no_native_confirm_or_emoji_in_mounted_ui():
    """Q-21/Q-22: no native confirm() dialogs and no emoji left in the web client."""
    emoji = re.compile("[\U0001F300-\U0001FAFF☀-⛿✀-➿]")
    bad = []
    for f in (WEB / "src").rglob("*.ts"):
        text = f.read_text(encoding="utf-8")
        if re.search(r"(?<![\w.])confirm\(", text):
            bad.append(f"confirm: {f.name}")
        if emoji.search(text):
            bad.append(f"emoji: {f.name}")
    assert bad == []


def test_dead_panels_are_gone():
    """Q-21: the unmounted timeline/replay/report panels were removed (the report lives in Insights)."""
    for name in ("timeline.ts", "replay.ts", "report.ts"):
        assert not (WEB / "src" / "panels" / name).exists()
    assert "/api/report/morning" in (WEB / "src" / "insights" / "insightsView.ts").read_text(encoding="utf-8")


def test_production_sourcemaps_are_hidden_and_legacy_vad_not_copied():
    """Q-34."""
    assert "sourcemap: 'hidden'" in (WEB / "vite.config.ts").read_text(encoding="utf-8")
    copy = (WEB / "scripts" / "copy-vad-assets.mjs").read_text(encoding="utf-8")
    assert "'silero_vad_legacy.onnx']" not in copy
