"""Unit tests for sandboxed Python and shell execution tools."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch
import tools.code_tools as code_tools
from tools.code_tools import _is_safe_cwd, run_python_snippet, run_shell_command


def test_is_safe_cwd(tmp_path, monkeypatch):
    ws = (tmp_path / "workspace").resolve()
    monkeypatch.setattr(code_tools, "_ALLOWED_CWD_ROOTS", [ws])
    assert _is_safe_cwd(ws) is True
    assert _is_safe_cwd(ws / "sub" / "dir") is True
    assert _is_safe_cwd(tmp_path) is False                       # the repo / parent is not the workspace
    assert _is_safe_cwd(tmp_path / "workspace2") is False        # prefix trick
    assert _is_safe_cwd(ws / ".." / "elsewhere") is False        # traversal
    assert _is_safe_cwd(Path("C:/Windows/System32")) is False


def test_default_workspace_is_inside_the_repo_not_a_hardcoded_drive():
    repo = Path(code_tools.__file__).resolve().parent.parent
    if "PETER_WORKSPACE" not in __import__("os").environ:
        assert code_tools._WORKSPACE_ROOT == (repo / "workspace").resolve()
    assert code_tools._ALLOWED_CWD_ROOTS == [code_tools._WORKSPACE_ROOT]


def test_run_python_snippet_success_silent_and_error(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    monkeypatch.setattr(code_tools, "_WORKSPACE_ROOT", ws)
    monkeypatch.setattr(code_tools, "_ALLOWED_CWD_ROOTS", [ws.resolve(), tmp_path.resolve()])

    res = run_python_snippet("print(6 * 7)")
    assert res.success is True
    assert "42" in res.output
    # Temp script must be cleaned up after execution
    assert list(ws.glob("peter_exec_*.py")) == []

    silent = run_python_snippet("x = 1 + 1")
    assert silent.success is True
    assert silent.output == "(No output)"

    failing = run_python_snippet("import sys; sys.stderr.write('boom'); sys.exit(2)")
    assert failing.success is False
    assert "exited with code 2" in failing.error
    assert "boom" in failing.output


def test_run_python_snippet_blocks_outside_cwd_and_handles_timeout(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    monkeypatch.setattr(code_tools, "_WORKSPACE_ROOT", ws)
    monkeypatch.setattr(code_tools, "_ALLOWED_CWD_ROOTS", [ws.resolve()])

    blocked = run_python_snippet("print(1)", cwd="C:/Windows")
    assert blocked.success is False
    assert "outside the workspace boundary" in blocked.error

    with patch("tools.code_tools.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="python", timeout=30)):
        timed_out = run_python_snippet("while True: pass")
    assert timed_out.success is False
    assert "timed out" in timed_out.error


def test_run_shell_command_success_blocks_and_errors(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    monkeypatch.setattr(code_tools, "_WORKSPACE_ROOT", ws)
    monkeypatch.setattr(code_tools, "_ALLOWED_CWD_ROOTS", [ws.resolve()])

    # Safety filter blocks dangerous patterns before subprocess is ever called
    for dangerous in ["rm -rf /", "shutdown /s", "format c:", "taskkill /F /IM python.exe"]:
        res_blk = run_shell_command(dangerous)
        assert res_blk.success is False
        assert "blocked by safety filter" in res_blk.error

    outside = run_shell_command("echo hi", cwd="C:/Windows")
    assert outside.success is False
    assert "outside the workspace boundary" in outside.error

    res_ok = run_shell_command("echo hello_shell")
    assert res_ok.success is True
    assert "hello_shell" in res_ok.output

    with patch("tools.code_tools.subprocess.run", return_value=MagicMock(returncode=1, stdout="", stderr="bad cmd")):
        res_fail = run_shell_command("bad_cmd")
    assert res_fail.success is False
    assert "exited with code 1" in res_fail.error

    with patch("tools.code_tools.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="ps", timeout=30)):
        res_to = run_shell_command("Start-Sleep 60")
    assert res_to.success is False
    assert "timed out" in res_to.error
