"""Parent-only tools for inspecting and cancelling running subagents.

Both tools operate on the :class:`~chibi.services.subagent_registry.SubagentRegistry`
singleton, the shared mutable resource sanctioned by the subagent-control
feature (AGENTS.md §5.2 declared scope). ``list_subagents`` only reads it;
``kill_subagent`` unregisters the targeted record and cancels its
``asyncio.Task``: those are its explicitly documented state changes. Every
lookup and every kill is scoped to the calling thread by the
``(storage_id, thread_id)`` pair from ``resolve_session_context``, so
subagents of other threads and users are invisible and untouchable.
"""

import datetime
from typing import Any, Unpack

from loguru import logger
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import gpt_settings
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.tool import ChibiTool
from chibi.services.providers.tools.utils import (
    AdditionalOptions,
    require_delivering_interface,
    resolve_session_context,
)
from chibi.services.subagent_registry import KillOutcome, SubagentRecord, subagent_registry


def _format_started_at(record: SubagentRecord) -> str:
    """Render a record's start time as HH:MM:SS UTC.

    Args:
        record: The subagent record whose start time is rendered.

    Returns:
        The formatted wall-clock start time.
    """
    started = datetime.datetime.fromtimestamp(record.started_at, tz=datetime.timezone.utc)
    return started.strftime("%H:%M:%S")


def _describe_record(record: SubagentRecord) -> str:
    """Render one registry record as a single model-readable line.

    The ``asyncio.Task`` is never exposed: only the id, model target, name,
    prompt preview and start time travel into the tool result.

    Args:
        record: The running-subagent record to describe.

    Returns:
        One line summarizing the subagent.
    """
    return (
        f"- subagent_id: {record.subagent_id} | model: {record.model_name} | provider: {record.provider_name} | "
        f"name: {record.subagent_name or '-'} | started: {_format_started_at(record)} UTC | "
        f'prompt: "{record.prompt_preview}"'
    )


class ListSubagentsTool(ChibiTool):
    """List the subagents currently running in the calling thread.

    Read-only over the :class:`~chibi.services.subagent_registry.SubagentRegistry`
    singleton, the shared mutable resource sanctioned for the subagent-control
    feature (AGENTS.md §5.2 declared scope): no registry state changes, no
    other side effects beyond the returned listing.
    """

    register = gpt_settings.allow_delegation
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="list_subagents",
            description=(
                "List subagents you have delegated to with delegate_task that are still running in this thread. "
                "Use it to see the subagent_id of a delegation you want to cancel with kill_subagent."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    )
    name = "list_subagents"

    @classmethod
    async def function(cls, **kwargs: Unpack[AdditionalOptions]) -> dict[str, Any]:
        """List running subagents of the current thread.

        The listing is scoped by the ``(storage_id, thread_id)`` pair resolved
        from the invocation payload, so only subagents delegated from this
        exact thread appear. Subagents of other threads and users are
        invisible here.

        Args:
            **kwargs: Tool invocation payload with the injected
                session-context options.

        Returns:
            ``{"response": ...}`` with one line per running subagent
            (subagent_id, model, provider, name, start time, prompt preview)
            or a clear empty-thread message.

        Raises:
            ToolException: If the interface cannot deliver to the user
                (subagents may not enumerate their siblings).
            ValueError: If no session context is available.
        """
        interface = cls.get_interface(kwargs=kwargs)
        require_delivering_interface(interface, tool_name=cls.name)
        caller_model = kwargs.get("caller_model", "unknown model")
        storage_id, thread_id = resolve_session_context(**kwargs)

        records = subagent_registry.list_for_thread(storage_id, thread_id)
        if not records:
            logger.log("TOOL", f"[{caller_model}] No running subagents in thread {thread_id}")
            return {"response": "No running subagents in this thread."}

        lines = sorted(_describe_record(record) for record in records)
        logger.log("TOOL", f"[{caller_model}] Listing {len(lines)} running subagents in thread {thread_id}")
        return {"response": "Running subagents in this thread:\n" + "\n".join(lines)}


class KillSubagentTool(ChibiTool):
    """Cancel one running subagent of the calling thread by its id.

    Mutates the :class:`~chibi.services.subagent_registry.SubagentRegistry`
    singleton, the shared mutable resource sanctioned for the
    subagent-control feature (AGENTS.md §5.2 declared scope): a successful
    kill unregisters the targeted record and cancels its ``asyncio.Task``.
    The cancellation is fire-and-forget: the killed task is never awaited
    here, and no ``CancelledError`` is caught or converted on this path.
    """

    register = gpt_settings.allow_delegation
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="kill_subagent",
            description=(
                "Cancel a subagent you previously started with delegate_task in this thread. Get the subagent_id "
                "from list_subagents or from the delegate_task result echo."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "subagent_id": {
                        "type": "string",
                        "description": (
                            "Id of the subagent to cancel. Take it from the list_subagents output or from the "
                            "subagent_id echoed by the delegate_task result."
                        ),
                    },
                },
                "required": ["subagent_id"],
            },
        ),
    )
    name = "kill_subagent"

    @classmethod
    async def function(cls, subagent_id: str | None = None, **kwargs: Unpack[AdditionalOptions]) -> dict[str, Any]:
        """Cancel one subagent owned by the current thread, fire-and-forget.

        Ownership is enforced by the ``(storage_id, thread_id)`` pair resolved
        from the invocation payload: an id belonging to another thread reads
        exactly like an unknown id, never disclosing its existence. The
        cancelled task is never awaited here (fire-and-forget), and
        ``CancelledError`` is never caught or converted.

        Args:
            subagent_id: Identifier of the subagent to cancel, or None when
                the argument is missing from the call.
            **kwargs: Tool invocation payload with the injected
                session-context options.

        Returns:
            ``{"response": ...}`` confirming the outcome: the subagent was
            cancelled, had already finished, or does not exist in this
            thread.

        Raises:
            ToolException: If ``subagent_id`` is missing or empty, or if the
                interface cannot deliver to the user (subagents may not kill
                their siblings).
            ValueError: If no session context is available.
        """
        interface = cls.get_interface(kwargs=kwargs)
        require_delivering_interface(interface, tool_name=cls.name)
        if not isinstance(subagent_id, str) or not subagent_id.strip():
            raise ToolException("The subagent_id argument is required: pass the id from list_subagents.")

        caller_model = kwargs.get("caller_model", "unknown model")
        storage_id, thread_id = resolve_session_context(**kwargs)

        # Capture the description before the kill: a successful kill removes
        # the record, so afterwards the name is no longer resolvable.
        record = subagent_registry.get_for_thread(storage_id=storage_id, thread_id=thread_id, subagent_id=subagent_id)
        description = record.model_name if record else subagent_id
        outcome = subagent_registry.kill(storage_id=storage_id, thread_id=thread_id, subagent_id=subagent_id)

        if outcome is KillOutcome.KILLED:
            logger.log("TOOL", f"[{caller_model}] Killed subagent {subagent_id} in thread {thread_id}")
            return {"response": f"Subagent {subagent_id} ({description}) was cancelled."}
        if outcome is KillOutcome.ALREADY_FINISHED:
            logger.log("TOOL", f"[{caller_model}] Subagent {subagent_id} had already finished")
            return {"response": f"Subagent {subagent_id} had already finished."}
        logger.log("TOOL", f"[{caller_model}] Kill of subagent {subagent_id} resolved as not found")
        return {"response": f"No running subagent with id {subagent_id} in this thread."}
