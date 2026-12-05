"""Unit tests for git operations and QA-gated commit tools."""

from unittest.mock import MagicMock, patch
from core.interfaces import ToolResult
from tools import git_tools


def test_git_basic_commands():
    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="M peter.py\n", stderr="")) as m:
        res = git_tools.git_status()
        assert res.success is True
        assert res.output == "M peter.py"
        assert m.call_args.args[0] == ["git", "status", "--short"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="* main\n", stderr="")) as m:
        res_list = git_tools.git_branch()
        assert res_list.success is True
        assert m.call_args.args[0] == ["git", "branch", "-a"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")) as m:
        res_new = git_tools.git_branch("feat/test")
        assert res_new.success is True
        assert m.call_args.args[0] == ["git", "checkout", "-b", "feat/test"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")) as m:
        res_sess = git_tools.create_session_branch("my-slug")
        assert res_sess.success is True
        assert m.call_args.args[0][0:2] == ["git", "checkout"]
        assert m.call_args.args[0][3].startswith("auto/")
        assert m.call_args.args[0][3].endswith("-my-slug")

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="abc123 init", stderr="")) as m:
        res_log = git_tools.git_log(max_count=3)
        assert res_log.success is True
        assert m.call_args.args[0] == ["git", "log", "-n3", "--oneline"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="reverted", stderr="")) as m:
        res_rev = git_tools.git_revert("abc123")
        assert res_rev.success is True
        assert m.call_args.args[0] == ["git", "revert", "--no-edit", "abc123"]


def test_git_stash_variants_and_error_handling():
    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="saved", stderr="")) as m:
        assert git_tools.git_stash("save").success is True
        assert m.call_args.args[0][:2] == ["git", "stash"]
        assert m.call_args.args[0][2] == "push"

        assert git_tools.git_stash("pop").success is True
        assert m.call_args.args[0] == ["git", "stash", "pop"]

        assert git_tools.git_stash("list").success is True
        assert m.call_args.args[0] == ["git", "stash", "list"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=1, stdout="", stderr="not a git repo")):
        res_fail = git_tools.git_status()
        assert res_fail.success is False
        assert "not a git repo" in res_fail.error

    with patch("tools.git_tools.subprocess.run", side_effect=OSError("git missing")):
        res_exc = git_tools.git_status()
        assert res_exc.success is False
        assert "Git command failed" in res_exc.error


def test_pytest_and_hypothesis_runners():
    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=0, stdout="5 passed", stderr="")) as m:
        res = git_tools.run_pytest("tests/unit")
        assert res.success is True
        assert res.output == "5 passed"
        assert m.call_args.args[0] == ["pytest", "tests/unit", "-v"]

    with patch("tools.git_tools.subprocess.run", return_value=MagicMock(returncode=1, stdout="1 failed", stderr="err")) as m:
        res_hyp = git_tools.run_hypothesis("tests/property")
        assert res_hyp.success is False
        assert res_hyp.error == "err"
        assert m.call_args.args[0] == ["pytest", "tests/property", "-v"]

    with patch("tools.git_tools.subprocess.run", side_effect=RuntimeError("spawn error")):
        assert git_tools.run_pytest().success is False
        assert git_tools.run_hypothesis().success is False


def test_git_commit_qa_gate():
    # QA fails -> commit rejected without staging/committing
    with patch("tools.git_tools.run_tests", return_value=ToolResult(success=False, output="1 failed", error="AssertionError")):
        with patch("tools.git_tools._run_git_cmd") as mock_git:
            res = git_tools.git_commit("feat: broken")
            assert res.success is False
            assert "COMMIT REJECTED" in res.error
            mock_git.assert_not_called()

    # QA passes -> stages and commits
    with patch("tools.git_tools.run_tests", return_value=ToolResult(success=True, output="all passed")):
        with patch("tools.git_tools._run_git_cmd", return_value=ToolResult(success=True, output="[main abc] feat: ok")) as mock_git:
            res_ok = git_tools.git_commit("feat: ok")
            assert res_ok.success is True
            assert mock_git.call_args_list[0].args[0] == ["add", "."]
            assert mock_git.call_args_list[1].args[0] == ["commit", "-m", "feat: ok"]

    # force_bypass_qa=True skips QA gate
    with patch("tools.git_tools.run_tests") as mock_tests:
        with patch("tools.git_tools._run_git_cmd", return_value=ToolResult(success=True, output="committed")) as mock_git:
            res_bypass = git_tools.git_commit("chore: wip", force_bypass_qa=True)
            assert res_bypass.success is True
            mock_tests.assert_not_called()
            assert mock_git.call_count == 2
