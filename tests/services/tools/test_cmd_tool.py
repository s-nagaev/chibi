"""Tests for the run_command_in_terminal tool description builder."""

import pytest

from chibi.config import gpt_settings
from chibi.services.providers.tools import cmd
from chibi.services.providers.tools.cmd import (
    RunCommandInTerminalTool,
    _build_background_param_description,
    _build_shell_description,
    _build_tool_description,
)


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


class TestAutoBackgroundWording:
    """Tests for the detach wording in the tool and parameter descriptions."""

    def test_tool_description_names_the_configured_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The description states the configured threshold, not a literal value."""
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 12.0)

        description = _build_tool_description()

        assert "longer than 12 seconds" in description
        assert "detached into a background task" in description
        assert description.startswith("Run command in the")

    def test_tool_description_omits_the_hint_when_detaching_is_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A zero threshold keeps the description free of any detach wording."""
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 0.0)

        description = _build_tool_description()

        assert "background task" not in description
        assert "asyncio.create_subprocess_shell()" in description

    def test_background_param_description_names_the_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The run_in_background parameter description follows the setting."""
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 2.5)

        params = RunCommandInTerminalTool.add_global_params()
        description = params["run_in_background"]["description"]

        assert "longer than 2.5 seconds" in description

    def test_background_param_description_without_detaching(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A disabled detach leaves the parameter description without a threshold."""
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 0.0)

        description = _build_background_param_description()

        assert "longer than" not in description
        assert "in background" in description

    def test_definition_carries_the_detach_wording(self) -> None:
        """The registered definition tells the model that a long command detaches."""
        if gpt_settings.terminal_auto_background_after_seconds <= 0:
            pytest.skip("auto-background is disabled in this environment")

        description = RunCommandInTerminalTool.definition["function"]["description"]

        assert "detached into a background task" in description
