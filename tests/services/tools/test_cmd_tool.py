"""Tests for the run_command_in_terminal tool description builder."""

import pytest

from chibi.services.providers.tools import cmd
from chibi.services.providers.tools.cmd import RunCommandInTerminalTool, _build_shell_description


class TestBuildShellDescription:
    """Tests for `_build_shell_description` and its use in the tool definition."""

    def test_fallback_posix_shell_when_shell_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unset $SHELL yields a POSIX fallback with no OS claim."""
        monkeypatch.delenv("SHELL", raising=False)

        description = _build_shell_description()

        assert "POSIX shell" in description
        assert "Darwin" not in description
        assert "macOS" not in description
        assert "Linux" not in description
        assert "asyncio.create_subprocess_shell()" in description

    def test_normal_path_zsh_on_darwin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A populated $SHELL on Darwin is reported as zsh on macOS."""
        monkeypatch.setenv("SHELL", "/bin/zsh")
        monkeypatch.setattr(cmd.platform, "system", lambda: "Darwin")

        description = _build_shell_description()

        assert description.startswith("Run command in the zsh shell (macOS).")
        assert "subprocess.run()" not in description

    def test_unknown_platform_omits_os(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A platform other than Darwin/Linux is left unmentioned."""
        monkeypatch.setenv("SHELL", "/bin/bash")
        monkeypatch.setattr(cmd.platform, "system", lambda: "SomeOtherOS")

        description = _build_shell_description()

        assert description.startswith("Run command in the bash shell.")
        assert "SomeOtherOS" not in description

    def test_tool_definition_is_wired_to_builder(self) -> None:
        """The class-level definition carries the derived description, not the old hardcode."""
        description = RunCommandInTerminalTool.definition["function"]["description"]

        assert "asyncio.create_subprocess_shell()" in description
        assert "subprocess.run()" not in description
        assert "MacOS" not in description
