"""Agent-facing tool for opening an existing file in the client's file viewer."""

from __future__ import annotations

from typing import Unpack

from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import application_settings
from chibi.constants import _STDIO_CLIENTS
from chibi.services.events.show_file_events import show_file_tracker
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.tool import ChibiTool
from chibi.services.providers.tools.utils import (
    AdditionalOptions,
    require_delivering_interface,
    resolve_local_file,
    resolve_session_context,
)

SHOW_FILE_TOOL_NAMES: frozenset[str] = frozenset({"show_file"})


class ShowFileTool(ChibiTool):
    """Open an existing file on disk in the client's file viewer pane."""

    register = application_settings.client in _STDIO_CLIENTS
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="show_file",
            description=(
                "Open an existing file on disk in the client's file viewer pane for demonstration. "
                "The file is only displayed: nothing is created or modified."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path of an existing file (absolute or ~-relative).",
                    },
                },
                "required": ["path"],
            },
        ),
    )
    name = "show_file"

    @classmethod
    async def function(cls, path: str, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        """Display an existing file in the client's file viewer pane.

        Args:
            path: Path of an existing file (absolute or ~-relative).
            kwargs: Additional options provided to the tool.

        Returns:
            A dictionary with a human-readable detail and the resolved path.

        Raises:
            ToolException: If the path is empty, the file does not exist, or the
                connected client cannot display files.
            PermissionError: If filesystem access is disabled.
        """
        interface = cls.get_interface(kwargs=kwargs)
        require_delivering_interface(interface, tool_name=cls.name)

        if not path or not path.strip():
            raise ToolException("File path cannot be empty.")

        resolved = resolve_local_file(path)
        _, thread_id = resolve_session_context(**kwargs)
        if not await show_file_tracker.show_file(thread_id, str(resolved)):
            raise ToolException("The connected client cannot display files.")
        return {"detail": f"Opened {resolved.name} in the file viewer.", "path": str(resolved)}
