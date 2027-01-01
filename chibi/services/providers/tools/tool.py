from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Coroutine, ParamSpec, TypeVar, cast
from uuid import uuid4

from loguru import logger
from openai.types.chat import ChatCompletionToolParam

from chibi.config import gpt_settings
from chibi.interfaces.interface import UserInterface
from chibi.services.events.tool_events import tool_event_tracker
from chibi.services.providers.tools.exceptions import LoopDetectedException, NoUserInterfaceProvidedException
from chibi.services.providers.tools.schemas import ToolResponseSchema
from chibi.services.providers.tools.utils import AdditionalOptions, CallTracker, delivers_to_user
from chibi.services.providers.utils import escape_and_truncate
from chibi.services.task_manager import task_manager

P = ParamSpec("P")
R = TypeVar("R")

ToolFunction = Callable[P, Coroutine[Any, Any, ToolResponseSchema]]
RegisteredFunctionsMap = dict[str, ToolFunction]
ToolsDefinitionMap = dict[str, ChatCompletionToolParam]

SUBAGENT_NAME_MAX_CHARS = 80

BACKGROUND_RUNNING_STATUS = "tool is running in background"
BACKGROUND_RUNNING_RESULT = "in progress"
BACKGROUND_RUNNING_DETAILS = "you'll receive the result when it ready"
AUTO_BACKGROUND_REFUSED_RESULT = (
    "The call outlived the auto-background threshold, but the bot is shutting down "
    "and cannot accept new background tasks, so the call was cancelled."
)

_TOOL_EVENT_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "interface",
        "user_id",
        "caller_model",
        "caller_provider",
        "caller_storage_id",
        "caller_thread_id",
        "telegram_context",
        "telegram_update",
        "caller_subagent_id",
    }
)


def _tool_event_args(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return the model-supplied tool arguments for a ``tool_event`` frame.

    The session-context keys injected by the provider layer are dropped so the
    frame carries only what the model actually asked the tool to do. Values are
    passed through unchanged; the transport applies the size cap.

    Args:
        kwargs: The full tool-invocation payload.

    Returns:
        The tool arguments without the injected session-context keys.
    """
    return {key: value for key, value in kwargs.items() if key not in _TOOL_EVENT_CONTEXT_KEYS}


def _tool_event_subagent_name(kwargs: dict[str, Any]) -> str | None:
    """Return the normalized ``subagent_name`` for a ``tool_event`` frame.

    Only the delegate tool supplies the parameter; every other tool resolves
    to ``None`` and its frames carry a null field. The value is trimmed and
    capped at :data:`SUBAGENT_NAME_MAX_CHARS` so a model-supplied blob never
    reaches the wire unbounded.

    Args:
        kwargs: The full tool-invocation payload.

    Returns:
        The trimmed, length-capped name, or None when the parameter is
        absent, empty or not a string.
    """
    value = kwargs.get("subagent_name")
    if not isinstance(value, str):
        return None
    normalized = value.strip()[:SUBAGENT_NAME_MAX_CHARS]
    return normalized or None


def _tool_event_subagent_id(kwargs: dict[str, Any]) -> str | None:
    """Return the ``subagent_id`` attribution for a ``tool_event`` frame.

    The provider layer injects the id of the delegating subagent instance
    into every tool payload it issues under the ``caller_subagent_id`` key
    (the ``caller_*`` prefix keeps it apart from any model-supplied tool
    argument), so a call made inside a subagent resolves to that id and a
    parent-level call resolves to ``None``. A non-string or blank value is
    dropped so only a real id reaches the wire.

    Args:
        kwargs: The full tool-invocation payload.

    Returns:
        The trimmed subagent id, or None when the call is parent-level.
    """
    value = kwargs.get("caller_subagent_id")
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _new_tool_call_id() -> str:
    """Mint a fresh stable identifier for one tool call.

    The id is generated when the start frame is produced and echoed verbatim
    on the matching end frame, so a client pairs the two deterministically
    instead of matching by name.

    Returns:
        A unique hex string identifying one tool call.
    """
    return uuid4().hex


def _tool_event_preview(response: ToolResponseSchema) -> str:
    """Return a textual preview of a tool result for a ``tool_event`` frame.

    Args:
        response: The tool response whose result is previewed.

    Returns:
        The result as-is when it is a string, otherwise its JSON rendering.
    """
    if isinstance(response.result, str):
        return response.result
    return json.dumps(response.result, ensure_ascii=False, default=str)


class _AutoBackgroundCall:
    """State shared by the auto-background race and the raced tool call.

    The raced call decides what to do with its result only once the result
    exists: a call that finished inside the threshold stays foreground and
    delivers nothing, a call that outlived it has already been handed to the
    task manager and must deliver its result through the interface and close
    the ``tool_event`` lifecycle.

    Attributes:
        thread_id: Session thread the call runs on, for ``tool_event`` frames.
        tool_call_id: Stable identifier of this call, shared by its frames.
        subagent_name: Subagent name carried on the frames, if any.
        subagent_id: Id of the subagent instance the call runs inside, if any.
        emit_frames: Whether the start frame was emitted for this call, so the
            matching end frame is emitted exactly once, or not at all.
        detached: Set by the race when the threshold fired, telling the raced
            call that it now runs as a background task.
    """

    def __init__(
        self,
        thread_id: int,
        tool_call_id: str,
        subagent_name: str | None,
        subagent_id: str | None,
        emit_frames: bool,
    ) -> None:
        """Initialize the state of one raced call."""
        self.thread_id = thread_id
        self.tool_call_id = tool_call_id
        self.subagent_name = subagent_name
        self.subagent_id = subagent_id
        self.emit_frames = emit_frames
        self.detached = False


class ChibiTool:
    register: bool
    definition: ChatCompletionToolParam
    name: str
    run_in_background_by_default: bool = False
    allow_model_to_change_background_mode: bool = True
    loop_warning: int = 5
    loop_break: int = 7
    auto_background_after: float | None = None

    @classmethod
    def add_global_params(cls) -> dict[str, Any]:
        return {
            "run_in_background": {
                "type": "boolean",
                "description": "Execute task in background. You'll receive a result when it done.",
                "default": cls.run_in_background_by_default,
            }
        }

    @classmethod
    def get_interface(cls, kwargs: AdditionalOptions | dict[str, Any]) -> UserInterface:
        if interface := kwargs.get("interface"):
            return interface
        raise NoUserInterfaceProvidedException

    @classmethod
    async def _get_tool_call_result(cls, *args, **kwargs) -> ToolResponseSchema:
        try:
            result = await cls.function(**kwargs)
            logger.log(
                "CALL",
                (
                    f"[{kwargs.get('caller_model', 'unknown model')}] Function '{cls.name}' called, "
                    f"result retrieved: {escape_and_truncate(result)}"
                ),
            )
            return ToolResponseSchema(tool_name=cls.name, status="ok", result=result)
        except Exception as e:
            logger.warning(f"[{kwargs.get('caller_model', 'unknown model')}] Tool {cls.name} raised an exception: {e}")
            return ToolResponseSchema(tool_name=cls.name, status="error", result=str(e))

    @classmethod
    async def _get_and_send_tool_call_result(cls, *args, **kwargs) -> ToolResponseSchema:
        """Resolve and deliver the tool result for a background run.

        The response is returned so the background ``tool_event`` wrapper can
        report the actual outcome: a tool function that failed internally
        resolves to an error-status response here, not to an exception.

        Args:
            *args: Positional arguments forwarded to the tool function.
            **kwargs: Keyword arguments forwarded to the tool function.

        Returns:
            The resolved tool response after it has been delivered.
        """
        from chibi.services.bot import handle_tool_response

        interface = cls.get_interface(kwargs)
        tool_call_result = await cls._get_tool_call_result(*args, **kwargs)
        await handle_tool_response(tool_response=tool_call_result, interface=interface)
        return tool_call_result

    @classmethod
    async def _run_foreground(cls, args: tuple[Any, ...], kwargs: dict[str, Any]) -> ToolResponseSchema:
        """Run a foreground tool call, emitting ``tool_event`` frames when opted in.

        Frames are emitted only for a live, in-session foreground call: a sink
        must be bound (the client declared the ``tool_events`` capability at
        handshake) and the call must resolve to a session thread. Top-level
        calls carry an interface and use its ``thread_id``. Sub-agent-internal
        calls carry the detached ``SubagentInterface`` (tool-layer-only
        injection; the parent's live interface is never propagated), whose
        ``thread_id`` is the parent session thread, so the IDE sink
        correlates the frame to the parent request still active on that
        thread; interface-less calls fall back to the ``caller_thread_id``
        the provider layer injects into every tool payload. Calls with
        neither an interface nor a ``caller_thread_id`` emit nothing.
        Background runs emit through the same tracker while they execute
        (see :meth:`tool`). Emission is best effort: the
        tracker swallows transport failures, so a broken stdout never affects
        the tool result.

        Args:
            args: Positional arguments forwarded to the tool function.
            kwargs: Keyword arguments forwarded to the tool function.

        Returns:
            The tool response, exactly as the plain foreground path returns it.
        """
        interface = kwargs.get("interface")
        if interface is not None:
            if getattr(interface, "is_closed", False) or not tool_event_tracker.enabled:
                return await cls._get_tool_call_result(*args, **kwargs)
            thread_id = interface.thread_id
        else:
            if not tool_event_tracker.enabled:
                return await cls._get_tool_call_result(*args, **kwargs)
            thread_id = kwargs.get("caller_thread_id")
            if thread_id is None:
                return await cls._get_tool_call_result(*args, **kwargs)
        subagent_name = _tool_event_subagent_name(kwargs)
        subagent_id = _tool_event_subagent_id(kwargs)
        tool_call_id = _new_tool_call_id()
        await tool_event_tracker.tool_started(
            thread_id,
            cls.name,
            _tool_event_args(kwargs),
            tool_call_id,
            subagent_name=subagent_name,
            subagent_id=subagent_id,
        )
        try:
            response = await cls._get_tool_call_result(*args, **kwargs)
        except Exception as exc:
            await tool_event_tracker.tool_finished(
                thread_id,
                cls.name,
                False,
                str(exc),
                tool_call_id,
                subagent_name=subagent_name,
                subagent_id=subagent_id,
            )
            raise
        await tool_event_tracker.tool_finished(
            thread_id,
            cls.name,
            response.status == "ok",
            _tool_event_preview(response),
            tool_call_id,
            subagent_name=subagent_name,
            subagent_id=subagent_id,
        )
        return response

    @classmethod
    async def _finish_background_with_event(
        cls,
        coro: Coroutine[Any, Any, ToolResponseSchema],
        thread_id: int,
        tool_call_id: str,
        subagent_name: str | None = None,
        subagent_id: str | None = None,
    ) -> ToolResponseSchema:
        """Run a spawned background tool call and emit its ``tool_event`` end frame.

        The matching start frame is emitted by :meth:`tool` right before the
        coroutine is handed to the task manager, so this wrapper only closes
        the lifecycle. ``_get_and_send_tool_call_result`` resolves tool
        failures internally and delivers them through the interface, so the
        returned response's status is the authoritative outcome: an
        error-status response reports ``ok`` false with the error as the
        preview, a normal completion reports ``ok`` true without a preview
        (the result reaches the client as a background message, not as a
        preview), and an exception in the delivery path reports ``ok`` false
        and is re-raised for the task manager. Emission is best effort and
        never masks the original failure.

        Args:
            coro: The background coroutine produced by
                :meth:`_get_and_send_tool_call_result`.
            thread_id: Session thread the parent request runs on.
            tool_call_id: Stable identifier of this call, the same value the
                start frame carried.
            subagent_name: Optional human-readable subagent name carried on
                the frame.
            subagent_id: Optional id of the subagent instance the call runs
                inside.

        Returns:
            The resolved tool response, so the wrapped coroutine keeps the
            same result type as the coroutine it replaces.

        Raises:
            Exception: Whatever the wrapped coroutine raises.
        """
        try:
            response = await coro
        except Exception as exc:
            await tool_event_tracker.tool_finished(
                thread_id,
                cls.name,
                False,
                str(exc),
                tool_call_id,
                subagent_name=subagent_name,
                subagent_id=subagent_id,
            )
            raise
        ok = response.status == "ok"
        await tool_event_tracker.tool_finished(
            thread_id,
            cls.name,
            ok,
            None if ok else _tool_event_preview(response),
            tool_call_id,
            subagent_name=subagent_name,
            subagent_id=subagent_id,
        )
        return response

    @classmethod
    def _auto_background_threshold(cls) -> float | None:
        """Return the seconds a call of this tool may run before it detaches.

        The ``auto_background_after`` class attribute is the static variant. A
        tool whose threshold is operator-configurable overrides this method to
        read the live setting, so a changed setting applies to the next call.

        Returns:
            The threshold in seconds, or None when the tool never auto-detaches.
        """
        return cls.auto_background_after

    @classmethod
    def _auto_background_threshold_for(cls, interface: Any) -> float | None:
        """Return the threshold that applies to a call under this interface.

        A call is eligible only when its interface may deliver to the user: a
        detached sub-agent interface resolves its calls inside the delegation,
        so detaching one would deliver the result nowhere.

        Args:
            interface: The interface the call runs under, or None.

        Returns:
            The threshold in seconds, or None when the call stays synchronous.
        """
        if interface is None or not delivers_to_user(interface):
            return None
        threshold = cls._auto_background_threshold()
        if threshold is None or threshold <= 0:
            return None
        return threshold

    @classmethod
    def _background_response(cls) -> ToolResponseSchema:
        """Build the response that reports a detached run to the model.

        Returns:
            The background response, identical for every detach path.
        """
        return ToolResponseSchema(
            tool_name=cls.name,
            status=BACKGROUND_RUNNING_STATUS,
            result=BACKGROUND_RUNNING_RESULT,
            additional_details=BACKGROUND_RUNNING_DETAILS,
        )

    @classmethod
    async def _run_auto_background(
        cls, args: tuple[Any, ...], kwargs: dict[str, Any], threshold: float
    ) -> ToolResponseSchema:
        """Run a tool call that detaches into the background past the threshold.

        The call runs as a task that is awaited for at most ``threshold``
        seconds. A call that finishes in time is an ordinary foreground call:
        the model receives its result and nothing is delivered. A call still
        running at the threshold is handed over to the task manager, the model
        is answered with the background response immediately, and the handed
        over task delivers the real result when it completes.

        Args:
            args: Positional arguments forwarded to the tool function.
            kwargs: Keyword arguments forwarded to the tool function.
            threshold: Seconds the call may run before it is detached.

        Returns:
            The foreground tool response, the background response, or an error
            response when the task manager refuses the handover.
        """
        interface: UserInterface = kwargs["interface"]
        emit_frames = tool_event_tracker.enabled and not getattr(interface, "is_closed", False)
        call = _AutoBackgroundCall(
            thread_id=interface.thread_id,
            tool_call_id=_new_tool_call_id(),
            subagent_name=_tool_event_subagent_name(kwargs),
            subagent_id=_tool_event_subagent_id(kwargs),
            emit_frames=emit_frames,
        )
        if emit_frames:
            await tool_event_tracker.tool_started(
                call.thread_id,
                cls.name,
                _tool_event_args(kwargs),
                call.tool_call_id,
                subagent_name=call.subagent_name,
                subagent_id=call.subagent_id,
            )
        work: asyncio.Task[ToolResponseSchema] = asyncio.create_task(cls._run_raced_call(args, kwargs, call))
        done, _pending = await asyncio.wait({work}, timeout=threshold)
        if work in done:
            response = work.result()
            if emit_frames:
                await tool_event_tracker.tool_finished(
                    call.thread_id,
                    cls.name,
                    response.status == "ok",
                    _tool_event_preview(response),
                    call.tool_call_id,
                    subagent_name=call.subagent_name,
                    subagent_id=call.subagent_id,
                )
            return response
        call.detached = True
        return await cls._hand_over_to_task_manager(work, kwargs, call)

    @classmethod
    async def _run_raced_call(
        cls, args: tuple[Any, ...], kwargs: dict[str, Any], call: _AutoBackgroundCall
    ) -> ToolResponseSchema:
        """Resolve the tool call, delivering the result when the call detached.

        This coroutine is the one raced against the threshold and, when the
        threshold fires, the one the task manager adopts, so the very task that
        produces the result also delivers it. Delivery cannot be decided up
        front because the result does not exist yet while the race runs.

        Args:
            args: Positional arguments forwarded to the tool function.
            kwargs: Keyword arguments forwarded to the tool function.
            call: State of the raced call.

        Returns:
            The resolved tool response.
        """
        response = await cls._get_tool_call_result(*args, **kwargs)
        if call.detached:
            await cls._deliver_detached_response(response, kwargs, call)
        return response

    @classmethod
    async def _deliver_detached_response(
        cls, response: ToolResponseSchema, kwargs: dict[str, Any], call: _AutoBackgroundCall
    ) -> None:
        """Deliver a detached call's result and close its tool event lifecycle.

        Args:
            response: The resolved tool response to deliver.
            kwargs: The tool invocation payload, carrying the interface the
                delivery goes through.
            call: State of the raced call, carrying its frame targets.

        Raises:
            Exception: Whatever the delivery raises, so the task manager logs
                the failed background run.
        """
        from chibi.services.bot import handle_tool_response  # Circular import avoidance

        interface: UserInterface = kwargs["interface"]
        try:
            await handle_tool_response(tool_response=response, interface=interface)
        except Exception as exc:
            if call.emit_frames:
                await tool_event_tracker.tool_finished(
                    call.thread_id,
                    cls.name,
                    False,
                    str(exc),
                    call.tool_call_id,
                    subagent_name=call.subagent_name,
                    subagent_id=call.subagent_id,
                )
            raise
        if call.emit_frames:
            await tool_event_tracker.tool_finished(
                call.thread_id,
                cls.name,
                response.status == "ok",
                _tool_event_preview(response),
                call.tool_call_id,
                subagent_name=call.subagent_name,
                subagent_id=call.subagent_id,
            )

    @classmethod
    async def _hand_over_to_task_manager(
        cls, work: asyncio.Task[ToolResponseSchema], kwargs: dict[str, Any], call: _AutoBackgroundCall
    ) -> ToolResponseSchema:
        """Hand a call that outlived the threshold to the task manager.

        The task that already runs the call is adopted as-is, so cancelling or
        shutting down through the task manager reaches the work itself. A
        refused handover (the task manager shutting down) cancels the task and
        answers with an error, never with a background status the model would
        wait on forever.

        Args:
            work: The task already running the tool call.
            kwargs: Keyword arguments forwarded to the tool function.
            call: State of the raced call, carrying its frame targets.

        Returns:
            The background response the model receives immediately, or the
            error response when the handover was refused.
        """
        task = task_manager.run_task(coro=work, user_id=kwargs.get("user_id", -1), thread_id=call.thread_id)
        if task is not None:
            return cls._background_response()
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        if call.emit_frames:
            await tool_event_tracker.tool_finished(
                call.thread_id,
                cls.name,
                False,
                AUTO_BACKGROUND_REFUSED_RESULT,
                call.tool_call_id,
                subagent_name=call.subagent_name,
                subagent_id=call.subagent_id,
            )
        return ToolResponseSchema(tool_name=cls.name, status="error", result=AUTO_BACKGROUND_REFUSED_RESULT)

    @classmethod
    async def tool(cls, *args, run_in_background: bool | None = None, **kwargs: Any) -> ToolResponseSchema:
        interface = kwargs.get("interface")
        if run_in_background is None:
            run_in_background = cls.run_in_background_by_default
        # Background runs deliver through the interface channel
        # (handle_tool_response -> send_tool_answer), so a detached
        # sub-agent interface (delivers_to_user == False) must stay
        # foreground: its calls resolve inside the delegation instead.
        background_run_ready = run_in_background and interface and getattr(interface, "delivers_to_user", True)

        printable_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("telegram_context", "telegram_update", "interface")
        }
        caller_model = kwargs.get("caller_model", "unknown model")
        logger.log(
            "CALL",
            (
                f"[{caller_model}] Calling a function '{cls.name}' "
                f"in {'background' if background_run_ready else 'foreground'} mode. "
                f"Args: {escape_and_truncate(printable_kwargs)}"
            ),
        )
        hit_count = CallTracker().track(
            model_name=caller_model, tool_name=cls.name, serializable_kwargs=printable_kwargs
        )
        if hit_count > cls.loop_break:
            raise LoopDetectedException(
                f"A cyclical call of the {cls.name} function by model {caller_model} has been interrupted."
            )

        if hit_count > cls.loop_warning:
            logger.warning(
                f"[{caller_model}] Model seems stuck in a loop calling tool '{cls.name}'. Call #{hit_count}."
            )
            return ToolResponseSchema(
                tool_name=cls.name,
                status="WARNING",
                result="ABORTED",
                additional_details=(
                    f"You have already called the same tool with the same parameters {hit_count} times in a row. "
                    "Most likely, you are stuck in a loop. STOP carrying out the task and clarify the "
                    "assignment with the user IMMEDIATELY!"
                ),
            )

        if not background_run_ready:
            threshold = cls._auto_background_threshold_for(interface)
            if threshold is not None:
                return await cls._run_auto_background(args, kwargs, threshold)
            return await cls._run_foreground(args, kwargs)

        # background_run_ready guarantees a truthy interface on this branch.
        thread_id = cast(UserInterface, interface).thread_id
        coro: Coroutine[Any, Any, ToolResponseSchema] = cls._get_and_send_tool_call_result(*args, **kwargs)
        subagent_name = _tool_event_subagent_name(kwargs)
        subagent_id = _tool_event_subagent_id(kwargs)
        if tool_event_tracker.enabled and not getattr(interface, "is_closed", False):
            # The parent request's id is resolved by the sink while it is
            # still active; after the parent's result frame the retained
            # per-thread slot takes over, so the frames correlate either way.
            tool_call_id = _new_tool_call_id()
            await tool_event_tracker.tool_started(
                thread_id,
                cls.name,
                _tool_event_args(kwargs),
                tool_call_id,
                subagent_name=subagent_name,
                subagent_id=subagent_id,
            )
            coro = cls._finish_background_with_event(
                coro, thread_id, tool_call_id, subagent_name=subagent_name, subagent_id=subagent_id
            )
        user_id = kwargs.get("user_id", -1)
        task_manager.run_task(coro=coro, user_id=user_id, thread_id=thread_id)
        return cls._background_response()

    @classmethod
    async def function(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if not cls.register:
            return None

        if gpt_settings.tools_whitelist and cls.name not in gpt_settings.tools_whitelist:
            return None

        if cls.allow_model_to_change_background_mode:
            cast(dict, cls.definition["function"]["parameters"]["properties"]).update(cls.add_global_params())

        RegisteredChibiTools.register(cls)


class RegisteredChibiTools:
    tools_map: dict[str, type[ChibiTool]] = {}

    @classmethod
    def get_tool_definitions(cls) -> list[ChatCompletionToolParam]:
        return [tool.definition for tool in cls.tools_map.values()]

    @classmethod
    def get_registered_functions(cls) -> RegisteredFunctionsMap:
        registered_functions = {name: tool.tool for name, tool in cls.tools_map.items()}
        registered_functions["stub_function"] = cls._stub_function
        return registered_functions

    @classmethod
    def register(cls, tool: type[ChibiTool]) -> None:
        cls.tools_map[tool.name] = tool

    @classmethod
    def deregister_tools(cls, tool_names: list[str]) -> None:
        for tool_name in tool_names:
            if tool_name not in cls.tools_map:
                continue
            cls.tools_map.pop(tool_name)
            logger.info(f"The tool {tool_name} had been deregistered.")

    @classmethod
    def get(cls, tool_name: str) -> ToolFunction:
        if chibi_tool_class := cls.tools_map.get(tool_name):
            return chibi_tool_class.tool
        logger.error(f"Function {tool_name} called but it's not registered.")
        return cls._stub_function

    @classmethod
    async def call(cls, tool_name: str, tools_args: dict[str, Any]) -> ToolResponseSchema:
        tool = cls.get(tool_name)
        return await tool(**tools_args)

    @classmethod
    async def _stub_function(cls, *args: Any, **kwargs: Any) -> ToolResponseSchema:
        """A stub function that is executed when the LLM calls a non-existent function.

        Returns:
            A ToolResponse object describing the error.
        """
        logger.log("TOOL", f"Running stub function. Args: {args}, kwargs: {kwargs}")
        return ToolResponseSchema(tool_name="stub", status="error", result="A non-existent function called")
