"""Versioned Chibi IDE JSONL protocol runner over stdin and stdout."""

import asyncio
import functools
import json
import sys
from pathlib import Path
from typing import Any, TypedDict, cast

from apscheduler.schedulers.base import STATE_STOPPED
from loguru import logger
from openai.types import CompletionUsage

from chibi.config import application_settings
from chibi.config.gpt import gpt_settings
from chibi.constants import IDE_STORAGE_ID, get_model_context_window
from chibi.exceptions import AttachmentValidationError, ConfigurationError, StorageError
from chibi.interfaces.attachment_delivery import attachment_frame_payload
from chibi.interfaces.scheduler_interface import (
    clear_stdio_attachment_emitter,
    clear_stdio_delivery_emitter,
    set_stdio_attachment_emitter,
    set_stdio_delivery_emitter,
)
from chibi.interfaces.stdio_interface import MAX_THREAD_NAME_LENGTH, StdioInterface
from chibi.models import AttachmentMeta, Message, ModelsUnavailableError
from chibi.schemas.app import ModelChangeSchema, UsageSchema
from chibi.services.bot import (
    handle_image_generation,
    handle_reset,
    handle_stop,
    handle_upload_vision,
    handle_user_prompt,
)
from chibi.services.events.cwd_events import cwd_tracker
from chibi.services.events.show_file_events import show_file_tracker
from chibi.services.events.subagent_events import subagent_tracker
from chibi.services.events.thread_name_events import thread_name_tracker
from chibi.services.events.tool_events import tool_event_tracker
from chibi.services.jobs import recover_agent_jobs
from chibi.services.scheduler import StdioScheduler, get_stdio_scheduler, register_retention_cleanup_job
from chibi.services.task_manager import task_manager
from chibi.services.usage_cache import UsageCacheStore
from chibi.services.user import (
    clone_thread_messages,
    get_default_chat_model,
    get_info,
    get_models_available,
    get_thread_name,
    set_active_model,
)
from chibi.storage.abstract import Database
from chibi.storage.attachments import ensure_attachments_capacity, validate_upload
from chibi.storage.database import inject_database

PROTOCOL_VERSION = 1
COMMANDS = [
    "/reset",
    "/stop",
    "/new_thread_with_current_context",
    "/rename_thread",
    "/model",
    "/imagine",
    "/info",
    "/help",
    "/quit",
    "/exit",
]
MAX_THOUGHTS_BYTES = 256 * 1024
THOUGHTS_TRUNCATION_MARKER = "\n[... LLM reasoning truncated: 256 KB limit reached ...]"
DELTA_FLUSH_INTERVAL = 0.2
DELTA_FLUSH_CHARS = 512
ACTIVE_MODEL_MARKER = "🟢"
ACTIVE_MODEL_MARKER_VARIATION_SELECTOR = "\ufe0f"
TOOL_EVENT_ARGS_MAX_CHARS = 2000
TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS = 2000


class _SubagentRequestState(TypedDict):
    """Per-thread subagent counters for the request that currently owns the thread."""

    request_id: str
    active: int
    total: int
    sealed: bool


def build_usage_payload(
    usage: UsageSchema | CompletionUsage | None, provider: str | None, model: str | None
) -> dict[str, Any] | None:
    """Shape provider usage data into the result-frame ``usage`` object.

    The numbers are exactly what the provider reported for the request that
    produced this answer, never an estimate. Input tokens include Anthropic
    cache reads and writes when they are reported separately, mirroring how
    ``UsageCacheStore`` computes the real prompt size. The emitted
    ``context_window`` is the effective ceiling ``min(model window,
    MAX_HISTORY_TOKENS)``: proactive summarization fires at
    ``MAX_HISTORY_TOKENS`` (default 200000), so the denominator the client
    sees must reflect that ceiling rather than the raw model window. When the
    backend has no curated context window for the model, ``context_window``
    falls back to ``MAX_HISTORY_TOKENS``: the backend's compaction threshold
    for unknown models is exactly that value, so advertising it is not
    fabrication (see ``chibi.services.user`` threshold logic).

    Args:
        usage: Usage object attached to the chat response, if the provider
            reported one.
        provider: Name of the provider that served the response.
        model: Name of the model that served the response.

    Returns:
        A dict with ``input_tokens``, ``output_tokens`` and ``context_window``,
        or None when no usage data is available.
    """
    if usage is None:
        return None
    input_tokens = usage.prompt_tokens
    cache_creation = getattr(usage, "cache_creation_input_tokens", None) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    # Anthropic-compatible APIs (Anthropic itself and MiniMax, which rides the
    # same Anthropic Messages path) report cached input outside input_tokens,
    # so the cache parts must be added. Every other provider includes cached
    # tokens inside its prompt token count already.
    if provider and provider.lower() in ("anthropic", "minimax"):
        input_tokens += cache_creation + cache_read
    context_window = get_model_context_window(model)
    if context_window is None:
        # Unknown model: the effective compaction ceiling IS max_history_tokens
        # (see chibi.services.user threshold logic), so advertise it instead
        # of null.
        context_window = gpt_settings.max_history_tokens
    else:
        # Effective ceiling: summarization triggers at MAX_HISTORY_TOKENS, so
        # cap the advertised window there.
        context_window = min(context_window, gpt_settings.max_history_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": usage.completion_tokens,
        "context_window": context_window,
    }


def _cap_thoughts(thoughts: str) -> str:
    """Cap reasoning text at :data:`MAX_THOUGHTS_BYTES` with a truncation marker.

    Truncation is byte-based so the emitted JSONL line stays within a
    predictable size regardless of content, and the LAST bytes are kept so
    the reasoning closest to the answer survives. A cut can only land on a
    UTF-8 character boundary because invalid leading bytes are dropped on
    decode.

    Args:
        thoughts: Full reasoning text captured for the request.

    Returns:
        The original text when it fits the cap, otherwise the marker
        prepended to the largest UTF-8-safe tail that leaves room for it.
    """
    encoded = thoughts.encode("utf-8")
    if len(encoded) <= MAX_THOUGHTS_BYTES:
        return thoughts
    budget = MAX_THOUGHTS_BYTES - len(THOUGHTS_TRUNCATION_MARKER.encode("utf-8"))
    return THOUGHTS_TRUNCATION_MARKER + encoded[-budget:].decode("utf-8", errors="ignore")


def _cap_tool_args(args: dict[str, Any]) -> dict[str, Any]:
    """Bound tool-call arguments to the ``tool_event`` wire budget.

    Values that are not JSON-serializable are stringified so the frame can
    always be encoded. When the JSON rendering fits
    :data:`TOOL_EVENT_ARGS_MAX_CHARS`, the normalized mapping is emitted as-is;
    otherwise the arguments are replaced by a single explicit
    ``{"_truncated": True}`` marker so the cap holds for any input rather than
    an arbitrary substring of a serialized blob.

    Args:
        args: The tool-call arguments as supplied by the model.

    Returns:
        A JSON-safe argument mapping bounded to the budget.
    """
    try:
        serialized = json.dumps(args, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        logger.warning("Dropping tool_event args: the payload is not JSON-serializable")
        return {}
    if len(serialized) <= TOOL_EVENT_ARGS_MAX_CHARS:
        return cast(dict[str, Any], json.loads(serialized))
    return {"_truncated": True}


def _cap_result_preview(result_preview: str | None) -> str | None:
    """Truncate a tool result preview to :data:`TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS`.

    Args:
        result_preview: The textual result preview, if any.

    Returns:
        The preview unchanged when it fits the cap, its leading slice otherwise,
        or None when there is nothing to preview.
    """
    if result_preview is None:
        return None
    if len(result_preview) <= TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS:
        return result_preview
    return result_preview[:TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS]


# Maps backend-internal error codes to the closest frontend-facing code.
# Codes without a clean frontend analog (malformed_request, not_initialized,
# unsupported_protocol_version, unknown_request, unknown_message, cancelled,
# request_failed) are kept as backend-internal codes and emitted verbatim.
_FRONTEND_CODE_MAP: dict[str, str] = {
    # Command / validation failures that map cleanly to the frontend contract.
    "invalid_argument": "invalid_request",
    "missing_model": "invalid_request",
    "missing_provider": "invalid_request",
    "model_not_allowed": "invalid_request",
    # Provider-side failures surfaced by the shared exception handler.
    "provider_error": "backend_error",
    "provider_configuration": "backend_error",
    "provider_authorization": "backend_error",
    "runtime_error": "backend_error",
    "provider_rate_limit": "rate_limited",
    # Transport-level codes with no clean frontend analog remain backend-internal.
    "malformed_request": "malformed_request",
    "unsupported_protocol_version": "unsupported_protocol_version",
    "not_initialized": "not_initialized",
    "unknown_request": "unknown_request",
    "unknown_message": "unknown_message",
    "request_failed": "request_failed",
    "cancelled": "cancelled",
    # Canonical frontend code used for future rate limiters.
    "rate_limited": "rate_limited",
}


def _frontend_code(code: str) -> str:
    """Translate a backend-internal error code to its frontend-facing form."""
    return _FRONTEND_CODE_MAP.get(code, code)


@inject_database
async def _get_thread_messages(db: Database, storage_id: int, thread_id: int) -> list[Message]:
    """Return the conversation history stored for one thread.

    Args:
        db: Database instance injected by :func:`chibi.storage.database.inject_database`.
        storage_id: The storage identity owning the thread.
        thread_id: The thread whose messages should be returned.

    Returns:
        The stored conversation messages; empty for unknown or empty threads.
    """
    user = await db.get_or_create_user(user_id=storage_id)
    return await db.get_conversation_messages(user=user, thread_id=thread_id)


@inject_database
async def _get_thread_attachments(db: Database, storage_id: int, thread_id: int) -> list[dict[str, Any]]:
    """Collect the attachment metadata persisted on a thread's messages.

    Args:
        db: Database instance injected by :func:`chibi.storage.database.inject_database`.
        storage_id: The storage identity owning the thread.
        thread_id: The thread whose attachments should be returned.

    Returns:
        One flat wire entry per persisted attachment, each carrying the
        owning ``message_id`` and ``role``; empty for threads without
        attachments.
    """
    user = await db.get_or_create_user(user_id=storage_id)
    messages = await db.get_conversation_messages(user=user, thread_id=thread_id)
    entries: list[dict[str, Any]] = []
    for message in messages:
        if not message.attachments:
            continue
        for meta in message.attachments:
            entry = {"message_id": message.id, "role": message.role}
            entry.update(attachment_frame_payload(meta))
            entries.append(entry)
    return entries


@inject_database
async def _get_thread_cwd(db: Database, storage_id: int, thread_id: int) -> str:
    """Resolve the effective working directory of one thread.

    Args:
        db: Database instance injected by :func:`chibi.storage.database.inject_database`.
        storage_id: The storage identity owning the thread.
        thread_id: The thread whose effective working directory is resolved.

    Returns:
        The value :meth:`chibi.models.ChibiUser.get_effective_working_dir`
        resolves to for the thread, normalized via ``expanduser`` so a
        legacy unexpanded ``~`` entry never reaches the wire.
    """
    user = await db.get_or_create_user(user_id=storage_id)
    return str(Path(user.get_effective_working_dir(thread_id=thread_id)).expanduser())


async def _apply_model_selection(
    interface: StdioInterface, models: list[ModelChangeSchema], selection: str
) -> list[str]:
    """Resolve a model selection token against the listing and activate the model.

    The token is read exactly as the ``/model`` command documents it: an empty
    token answers the numbered listing, a 1-based index addresses a listing
    position, and any other token selects a model. Ids (``name``) are matched
    before display names, because the active model's display name carries the
    ``🟢`` marker prepended by the listing (see
    :func:`chibi.services.user.get_models_available`), which makes the id the
    reliable way to address a model from a client.

    Args:
        interface: Request-local interface the activation is persisted on.
        models: Models available on the interface thread, in listing order.
        selection: Selection token: empty string, 1-based index, model id or
            display name.

    Returns:
        The response lines describing the outcome. An empty list means the
        selection was rejected and ``interface.error_code`` carries the error.
    """
    if not selection:
        return [
            "\n".join(f"{index}. {model.display_name} ({model.provider})" for index, model in enumerate(models, 1))
            or "No models available."
        ]
    selected: ModelChangeSchema | None = None
    if selection.isdigit() and 1 <= int(selection) <= len(models):
        selected = models[int(selection) - 1]
    else:
        selected = next((model for model in models if model.name == selection), None)
        if selected is None:
            selected = next((model for model in models if model.display_name == selection), None)
    if selected is None:
        available_models = ", ".join(model.display_name for model in models) or "none"
        interface.error_code = "invalid_argument"
        interface.error_message = f"Unknown model selection. Available models: {available_models}."
        return []
    await set_active_model(interface=interface, model=selected)
    return [f"Selected model: {selected.display_name} ({selected.provider})"]


def _clean_display_name(display_name: str) -> str:
    """Return a model display name without the active-selection marker.

    The listing prefixes the active model's display name with the ``🟢``
    marker and appends a variation selector right after the name (see
    :func:`chibi.services.user.get_models_available`). The protocol frame
    carries the same information as a boolean ``active`` flag, so the marker
    and its variation selector are stripped from the wire name. A name
    without the marker is returned unchanged.

    Args:
        display_name: Display name as produced by the model listing.

    Returns:
        The display name without the active-selection marker.
    """
    if not display_name.startswith(ACTIVE_MODEL_MARKER):
        return display_name
    stripped = display_name[len(ACTIVE_MODEL_MARKER) :].lstrip(" ")
    if stripped.endswith(ACTIVE_MODEL_MARKER_VARIATION_SELECTOR):
        stripped = stripped[: -len(ACTIVE_MODEL_MARKER_VARIATION_SELECTOR)]
    return stripped


def _models_result_entry(model: ModelChangeSchema) -> dict[str, Any]:
    """Shape one listing entry into its ``models_result`` representation.

    Args:
        model: Model as returned by the listing; the entry of the model
            active on the requesting thread carries the ``🟢`` marker in its
            display name, which is what the ``active`` flag is derived from.

    Returns:
        The wire entry: model id, provider, marker-free display name, the
        active flag, and the image-generation capability.
    """
    return {
        "name": model.name,
        "provider": model.provider,
        "display_name": _clean_display_name(model.display_name),
        "active": ACTIVE_MODEL_MARKER in model.display_name,
        "image_generation": model.image_generation,
    }


class StdioRunner:
    """Run the versioned Chibi IDE JSONL protocol over stdin and stdout."""

    def __init__(self) -> None:
        """Initialize the transport state."""
        self._initialized = False
        self.client_name: str | None = None
        self.client_version: str | None = None
        self._stopping = False
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._thread_requests: dict[int, int] = {}
        self._active_clones: set[int] = set()
        self._background_messages_enabled = False
        self._thoughts_enabled = False
        self._subagent_events_enabled = False
        self._tool_events_enabled = False
        self._cwd_updates_enabled = False
        self._thread_renames_enabled = False
        self._streaming_enabled = False
        self._media_enabled = False
        self._show_file_enabled = False
        self._cwd_emitted_threads: set[int] = set()
        self._thread_name_emitted_threads: set[int] = set()
        self._session_threads: set[int] = set()
        self._cwd_emissions: set[asyncio.Task[None]] = set()
        self._thread_name_emissions: set[asyncio.Task[None]] = set()
        self._attachment_emissions: set[asyncio.Task[None]] = set()
        self._show_file_emissions: set[asyncio.Task[None]] = set()
        self._subagent_requests: dict[int, _SubagentRequestState] = {}
        self._subagent_emissions: set[asyncio.Task[None]] = set()
        self._active_requests: dict[int, str] = {}
        self._last_requests: dict[int, str] = {}
        self._delta_requests: dict[str, int] = {}
        self._delta_buffers: dict[str, list[str]] = {}
        self._delta_last_flush: dict[str, float] = {}
        self._delta_timers: dict[str, asyncio.Task[None]] = {}
        self._delta_flush_locks: dict[str, asyncio.Lock] = {}
        self._scheduler: StdioScheduler | None = None
        self._scheduler_started = False
        self.exit_code = 0
        self._stdout_lock = asyncio.Lock()

    async def _write(self, message: dict[str, Any]) -> None:
        """Write one protocol frame to stdout as a UTF-8 encoded JSONL line.

        The write is serialized on the stdout lock so wire lines are never
        interleaved, and it is delegated to :meth:`_write_line` so emitters
        that already hold the lock can reuse the same encoding path.

        Args:
            message: JSON-compatible protocol message.
        """
        async with self._stdout_lock:
            await self._write_line(message)

    async def _write_line(self, message: dict[str, Any]) -> None:
        """Write one protocol frame line; the caller must hold the stdout lock.

        The frame is written to the binary stdout buffer so the wire protocol
        stays strictly UTF-8 regardless of the console locale or code page
        (a cp1252 console on Windows cannot encode Cyrillic text otherwise).
        Streams without a binary buffer fall back to a plain text write.

        Args:
            message: JSON-compatible protocol message.
        """
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is None:
            sys.stdout.write(line)
            sys.stdout.flush()
            return
        buffer.write(line.encode("utf-8"))
        buffer.flush()

    async def _error(self, code: str, message: str, request_id: str | None = None, **extra: Any) -> None:
        """Write a correlated protocol error."""
        await self._write(
            {"type": "error", "request_id": request_id, "code": _frontend_code(code), "message": message, **extra}
        )

    async def _emit_background_message(
        self,
        thread_id: int,
        content: str,
        model: str | None = None,
        provider: str | None = None,
        thoughts: str | None = None,
    ) -> None:
        """Write one out-of-band background message frame to stdout.

        The frame shares the regular stdout write lock, so wire lines are
        never interleaved. On a write failure the message is logged and
        dropped: background delivery is best effort and there is no
        request id to correlate an error frame to. The continuation turn's
        reasoning rides on the frame only when the client opted in to
        thoughts at handshake, capped like result-frame reasoning.

        Args:
            thread_id: Thread the background task was spawned from.
            content: Assistant text being delivered.
            model: Model that produced the answer, if known.
            provider: Provider that produced the answer, if known.
            thoughts: Reasoning captured for the continuation turn, if any.
        """
        frame: dict[str, Any] = {"type": "message", "thread_id": thread_id, "content": content}
        if model is not None:
            frame["model"] = model
        if provider is not None:
            frame["provider"] = provider
        if thoughts is not None and self._thoughts_enabled:
            frame["thoughts"] = _cap_thoughts(thoughts)
        try:
            await self._write(frame)
        except Exception:
            logger.exception("Failed to deliver a background message for thread {}", thread_id)

    async def _emit_scheduler_message(self, thread_id: int, content: str, thoughts: str | None = None) -> None:
        """Deliver one scheduled-job message as an unsolicited message frame.

        Session-level delivery sink registered at handshake for
        :class:`chibi.interfaces.scheduler_interface.StdioSchedulerInterface`:
        scheduler jobs fire outside any request context, so the emitter is
        session-level rather than request-scoped. The frame reuses the regular
        background-message machinery (same frame shape, same stdout write
        lock), so scheduler emissions serialize with request frames on the
        wire. Reasoning buffered by the interface during the job rides the
        frame as the ``thoughts`` key, capped like result-frame reasoning and
        gated on the client's thoughts capability. Delivery is dropped when
        the client did not declare the ``background_messages`` capability, and
        per the stale-thread policy it is skipped when the payload thread has
        not been seen in this session (threads are client-minted per session,
        so a thread id surviving from a previous session's persisted job store
        is stale). The job itself still ran: only the answer delivery is
        skipped.

        Args:
            thread_id: Payload thread the job is bound to.
            content: Text to deliver (agent answer, notify text, or failure note).
            thoughts: Reasoning buffered during the job, if any.
        """
        if not self._background_messages_enabled:
            logger.debug(
                "Dropping scheduled job message for thread {}: client did not declare background_messages",
                thread_id,
            )
            return
        if thread_id not in self._session_threads:
            logger.info(
                "Skipping scheduled job delivery for thread {}: the thread does not exist in the current session.",
                thread_id,
            )
            return
        await self._emit_background_message(thread_id, content, thoughts=thoughts)

    def _spawn_agent_event(
        self,
        thread_id: int,
        request_id: str,
        event: str,
        active: int,
        total: int,
        name: str | None,
        subagent_id: str | None = None,
        force: bool = False,
    ) -> None:
        """Schedule one agent_event frame for fire-and-forget delivery.

        The counters are snapshotted here so the wire values stay correct no
        matter when the emission task actually runs. Emission must never
        block or serialize subagent execution, so the task is simply left to
        contend for the stdout lock on its own.

        Args:
            thread_id: Thread whose request owns the counters.
            request_id: Request the event belongs to.
            event: Either ``started`` or ``finished``.
            active: Snapshot of running subagents for the request.
            total: Snapshot of spawned subagents for the request.
            name: Trivially available subagent label, if any.
            subagent_id: Unique identifier of the subagent instance, if any.
            force: Bypass the per-thread accept check (kill-flush and the drained-state retirement finish).
        """
        if not self._subagent_events_enabled:
            return
        try:
            task = asyncio.get_running_loop().create_task(
                self._emit_agent_event(thread_id, request_id, event, active, total, name, subagent_id, force)
            )
        except RuntimeError:
            logger.debug("No running loop for an agent_event on thread {}", thread_id)
            return
        self._subagent_emissions.add(task)
        task.add_done_callback(self._subagent_emissions.discard)

    async def _emit_agent_event(
        self,
        thread_id: int,
        request_id: str,
        event: str,
        active: int,
        total: int,
        name: str | None,
        subagent_id: str | None = None,
        force: bool = False,
    ) -> None:
        """Write one subagent lifecycle frame to stdout.

        The accept-or-drop decision happens while the stdout lock is held,
        so an event can never land under a replaced state: a missing state
        or a mismatching request id drops the event here. A request seals
        its state right before its result frame is written; a sealed state
        whose counters are drained drops further events, while a sealed
        state that still counts running background subagents keeps
        accepting events so their lifecycle stays visible after the result.
        Kill-flush events and the retirement finish of a drained retained
        state pass ``force`` because their state has already been retired.
        On a write failure the frame is logged and dropped, mirroring the
        background message policy.

        Args:
            thread_id: Thread whose request owns the counters.
            request_id: Request the event belongs to.
            event: Either ``started`` or ``finished``.
            active: Snapshot of running subagents for the request.
            total: Snapshot of spawned subagents for the request.
            name: Trivially available subagent label, if any.
            subagent_id: Unique identifier of the subagent instance, if any.
            force: Bypass the per-thread accept check (kill-flush and the drained-state retirement finish).
        """
        frame: dict[str, Any] = {
            "type": "agent_event",
            "request_id": request_id,
            "event": event,
            "active": active,
            "total": total,
        }
        if name is not None:
            frame["name"] = name
        if subagent_id is not None:
            frame["id"] = subagent_id
        async with self._stdout_lock:
            if not self._subagent_events_enabled:
                return
            if not force:
                state = self._subagent_requests.get(thread_id)
                if state is None or state["request_id"] != request_id or (state["sealed"] and state["active"] <= 0):
                    logger.debug("Dropping a late agent_event for thread {}", thread_id)
                    return
            try:
                await self._write_line(frame)
            except Exception:
                logger.exception("Failed to deliver an agent_event for thread {}", thread_id)

    def begin_request(self, thread_id: int, request_id: str) -> None:
        """Register the request that currently owns a thread.

        The active-request map is populated for EVERY request, independently
        of the ``subagents`` capability gate, because it is the resolution
        source for ``tool_event`` frames: a client that opted in to
        ``tool_events`` but not ``subagents`` must still see its tool calls, so
        the map can never live behind the subagent counters. Reusing the gated
        subagent state would silently drop every tool_event for such a client.

        A new request always counts from zero. An existing live state with
        non-zero counters is kept: it belongs to a still-running request on
        the same thread (its result frame has not been written yet), and
        wiping it would hide the in-flight subagents from the kill-flush. A
        sealed post-result state is retired first; when it still counts
        running background subagents, exactly one authoritative zero-active
        finished frame is emitted for the old request so the client never
        keeps a stale counter across requests.

        Args:
            thread_id: Thread the request runs on.
            request_id: Identifier of the starting request.
        """
        self._active_requests[thread_id] = request_id
        if not self._subagent_events_enabled:
            return
        state = self._subagent_requests.get(thread_id)
        if state is not None:
            if not state["sealed"] and (state["active"] or state["total"]):
                return
            if state["active"] > 0:
                self._spawn_agent_event(thread_id, state["request_id"], "finished", 0, state["total"], None, force=True)
        self._subagent_requests[thread_id] = {"request_id": request_id, "active": 0, "total": 0, "sealed": False}

    def seal_request(self, thread_id: int, request_id: str) -> None:
        """Seal the counters once the request's terminal frame is being written.

        Called synchronously right before the terminal frame of the request
        is written. A sealed state with drained counters drops all further
        events (both here via :meth:`_emit_agent_event` and by being retired
        in :meth:`end_request`), while a sealed state that still counts
        running background subagents is retained and keeps accepting events
        until it drains.

        Args:
            thread_id: Thread the request runs on.
            request_id: Identifier of the sealing request.
        """
        state = self._subagent_requests.get(thread_id)
        if state is not None and state["request_id"] == request_id:
            state["sealed"] = True

    def end_request(self, thread_id: int, request_id: str) -> None:
        """Retire the counters of a finished request.

        The active-request map entry is dropped first (only when this request
        still owns the thread, so a newer request on the same thread is never
        evicted), which closes the ``tool_event`` emission gate for this
        request. The finished request id is retained in the per-thread
        ``_last_requests`` slot, though: continuation turns spawned by
        ``send_tool_answer`` (background delegations and their subagents)
        never call :meth:`begin_request`, so post-settle ``tool_event``
        frames resolve their request id from the slot instead of the map and
        are still emitted. A newer request overwrites the slot via its own
        :meth:`end_request`. A sealed subagent state that still counts
        running background
        subagents is retained instead of retired: their natural finishes keep
        emitting lifecycle frames after the result, and the last finish
        retires the state (:meth:`subagent_finished`), as do :meth:`kill_flush`
        and the next :meth:`begin_request` on the thread.

        Args:
            thread_id: Thread the request ran on.
            request_id: Identifier of the finishing request.
        """
        if self._active_requests.get(thread_id) == request_id:
            self._active_requests.pop(thread_id, None)
            self._last_requests[thread_id] = request_id
        state = self._subagent_requests.get(thread_id)
        if state is not None and state["request_id"] == request_id:
            if state["sealed"] and state["active"] > 0:
                return
            self._subagent_requests.pop(thread_id, None)

    def subagent_started(self, thread_id: int, name: str | None = None, subagent_id: str | None = None) -> None:
        """Count an accepted subagent start and emit the started event.

        Starts are also accepted on a retained post-result state, so a
        background delegation that begins after its parent's result frame
        still becomes visible on the wire.

        Args:
            thread_id: Thread whose running or retained request owns the counters.
            name: Trivially available subagent label (the delegated model), if any.
            subagent_id: Unique identifier of the subagent instance, if any.
        """
        state = self._subagent_requests.get(thread_id)
        if state is None:
            return
        state["active"] += 1
        state["total"] += 1
        self._spawn_agent_event(
            thread_id, state["request_id"], "started", state["active"], state["total"], name, subagent_id
        )

    def subagent_finished(self, thread_id: int, name: str | None = None, subagent_id: str | None = None) -> None:
        """Count a subagent finish and emit the finished event.

        The last natural finish emits the zero-active event the client uses
        to hide its spinner line. On a retained post-result state that
        zero-active finish also retires the state, and it is force-emitted
        because the state is already gone when the emission task runs.
        Finishes that match no counted start are ignored.

        Args:
            thread_id: Thread whose running or retained request owns the counters.
            name: Trivially available subagent label, if any.
            subagent_id: Unique identifier of the subagent instance, if any.
        """
        state = self._subagent_requests.get(thread_id)
        if state is None or state["active"] <= 0:
            return
        state["active"] -= 1
        if state["sealed"] and state["active"] == 0:
            self._subagent_requests.pop(thread_id, None)
            self._spawn_agent_event(
                thread_id, state["request_id"], "finished", 0, state["total"], name, subagent_id, force=True
            )
            return
        self._spawn_agent_event(
            thread_id, state["request_id"], "finished", state["active"], state["total"], name, subagent_id
        )

    def kill_flush(self, thread_id: int) -> None:
        """Emit the single kill-flush event for a killed or reset request.

        Called after a successful /stop or /reset killed the thread's
        background processes. When in-flight counters existed — including a
        retained post-result state — exactly one ``finished`` event with
        ``active`` 0 and no name is force-emitted; it is the authoritative
        reset for clients, because individually killed subagents never
        report their own finished events. The state is retired first, so
        late cleanup-path emissions become no-ops.

        Args:
            thread_id: Thread whose request state is being retired.
        """
        state = self._subagent_requests.pop(thread_id, None)
        if state is None or state["active"] <= 0:
            return
        self._spawn_agent_event(thread_id, state["request_id"], "finished", 0, state["total"], None, force=True)

    async def drain_subagent_events(self) -> None:
        """Wait until every in-flight agent_event emission task has finished."""
        if self._subagent_emissions:
            await asyncio.gather(*list(self._subagent_emissions), return_exceptions=True)

    async def tool_started(
        self,
        thread_id: int,
        name: str,
        args: dict[str, Any],
        tool_call_id: str,
        subagent_name: str | None = None,
        subagent_id: str | None = None,
    ) -> None:
        """Write one ``tool_event`` start frame for the active request on a thread.

        The owning request id is resolved from the dedicated active-request map,
        never from the gated subagent state, so a client that declared
        ``tool_events`` without ``subagents`` still receives its tool calls.
        When the map has no live request on the thread (a background
        continuation after the request finished) the id falls back to the
        retained last-request slot kept by :meth:`end_request`, so frames
        from continuation turns still correlate to the parent request. Only
        a thread that never ran a request in this session resolves to
        nothing and is dropped. The args payload is bounded
        by :func:`_cap_tool_args`. The ``tool_call_id`` is the caller-minted
        pairing key echoed verbatim on the matching end frame. The optional
        ``subagent_name`` and ``subagent_id`` travel on the frame as
        string-or-null fields; ``subagent_id`` is non-null only for calls
        issued inside a subagent instance. On a write failure the frame is
        logged and dropped, mirroring the background message policy.

        Args:
            thread_id: Thread whose active request owns the tool call.
            name: The tool name being invoked.
            args: The tool arguments, as supplied by the model.
            tool_call_id: Stable identifier of this tool call, echoed on the
                matching end frame.
            subagent_name: Optional human-readable subagent name.
            subagent_id: Optional identifier of the subagent instance the
                call was issued inside.
        """
        if not self._tool_events_enabled:
            return
        request_id = self._active_requests.get(thread_id)
        if request_id is None:
            request_id = self._last_requests.get(thread_id)
        if request_id is None:
            logger.debug("Dropping a tool_event start for thread {}: no active request", thread_id)
            return
        frame: dict[str, Any] = {
            "type": "tool_event",
            "request_id": request_id,
            "phase": "start",
            "name": name,
            "args": _cap_tool_args(args),
            "tool_call_id": tool_call_id,
            "subagent_name": subagent_name,
            "subagent_id": subagent_id,
        }
        try:
            await self._write(frame)
        except Exception:
            logger.exception("Failed to deliver a tool_event start for thread {}", thread_id)

    async def tool_finished(
        self,
        thread_id: int,
        name: str,
        ok: bool,
        result_preview: str | None,
        tool_call_id: str,
        subagent_name: str | None = None,
        subagent_id: str | None = None,
    ) -> None:
        """Write one ``tool_event`` end frame for the active request on a thread.

        The owning request id is resolved from the dedicated active-request map
        (:meth:`tool_started`), with the same retained last-request fallback
        for post-settle continuation turns. A call on a thread that never ran
        a request in this session is dropped. The result preview is truncated
        to :data:`TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS`; it is omitted only when
        there is no result to preview. The ``tool_call_id`` is the same value
        the matching start frame carried, so a client pairs start and end by
        id. The optional ``subagent_name`` and ``subagent_id`` travel on the
        frame as string-or-null fields. On a write failure the frame is
        logged and dropped.

        Args:
            thread_id: Thread whose active request owns the tool call.
            name: The tool name that finished.
            ok: Whether the tool reported a successful result.
            result_preview: A textual preview of the tool result, if any.
            tool_call_id: Stable identifier of this tool call, the same value
                the matching start frame carried.
            subagent_name: Optional human-readable subagent name.
            subagent_id: Optional identifier of the subagent instance the
                call was issued inside.
        """
        if not self._tool_events_enabled:
            return
        request_id = self._active_requests.get(thread_id)
        if request_id is None:
            request_id = self._last_requests.get(thread_id)
        if request_id is None:
            logger.debug("Dropping a tool_event end for thread {}: no active request", thread_id)
            return
        frame: dict[str, Any] = {
            "type": "tool_event",
            "request_id": request_id,
            "phase": "end",
            "name": name,
            "ok": ok,
            "tool_call_id": tool_call_id,
            "subagent_name": subagent_name,
            "subagent_id": subagent_id,
        }
        preview = _cap_result_preview(result_preview)
        if preview is not None:
            frame["result_preview"] = preview
        try:
            await self._write(frame)
        except Exception:
            logger.exception("Failed to deliver a tool_event end for thread {}", thread_id)

    async def _emit_cwd_update(self, thread_id: int) -> None:
        """Write one ``cwd_update`` frame to stdout.

        The frame reports the effective working directory of the agent state
        for the given thread — the exact value
        :meth:`chibi.models.ChibiUser.get_effective_working_dir` resolves to,
        normalized via ``expanduser``. It is a non-terminal, thread-scoped,
        pure frontend-state update: like ``status``/``agent_event`` it never
        affects a request lifecycle. Emission is gated on the ``cwd_updates``
        capability, so v1 clients that never opted in see zero behavioral
        change. On a resolution or write failure the frame is logged and
        dropped: the update is best effort and there is no request id to
        correlate an error frame to.

        Args:
            thread_id: Thread whose effective working directory is reported.
        """
        if not self._cwd_updates_enabled:
            return
        try:
            cwd = await _get_thread_cwd(storage_id=IDE_STORAGE_ID, thread_id=thread_id)
        except Exception:
            logger.exception("Failed to resolve the working directory for thread {}", thread_id)
            return
        try:
            await self._write({"type": "cwd_update", "thread_id": thread_id, "cwd": cwd})
        except Exception:
            logger.exception("Failed to deliver a cwd_update for thread {}", thread_id)

    def cwd_changed(self, thread_id: int) -> None:
        """Schedule one ``cwd_update`` frame for fire-and-forget delivery.

        Sink callback invoked by :data:`chibi.services.events.cwd_events.cwd_tracker`
        when deep code (the ``set_working_dir`` tool) changes a thread's
        effective working directory. Emission must never block or serialize
        tool execution, so the task is simply left to contend for the stdout
        lock on its own.

        Args:
            thread_id: Thread whose effective working directory changed.
        """
        try:
            task = asyncio.get_running_loop().create_task(self._emit_cwd_update(thread_id))
        except RuntimeError:
            logger.debug("No running loop for a cwd_update on thread {}", thread_id)
            return
        self._cwd_emissions.add(task)
        task.add_done_callback(self._cwd_emissions.discard)

    async def drain_cwd_updates(self) -> None:
        """Wait until every in-flight cwd_update emission task has finished."""
        if self._cwd_emissions:
            await asyncio.gather(*list(self._cwd_emissions), return_exceptions=True)

    async def show_file(self, thread_id: int, path: str) -> None:
        """Schedule one ``show_file`` frame for the client's viewer.

        Sink callback invoked by
        :data:`chibi.services.events.show_file_events.show_file_tracker` when
        the ``show_file`` tool asks the client to display a file. Delivery is
        fire-and-forget so a slow stdout never blocks tool execution; the
        tracker awaits only this scheduling step. Nothing is scheduled when
        the client did not declare the ``file_viewer`` capability.

        Args:
            thread_id: Thread that requested the file.
            path: Absolute path of the file to display.
        """
        if not self._show_file_enabled:
            return
        try:
            task = asyncio.get_running_loop().create_task(self._emit_show_file(thread_id, path))
        except RuntimeError:
            logger.debug("No running loop for a show_file on thread {}", thread_id)
            return
        self._show_file_emissions.add(task)
        task.add_done_callback(self._show_file_emissions.discard)

    async def _emit_show_file(self, thread_id: int, path: str) -> None:
        """Write one ``show_file`` frame to stdout.

        The owning request id is resolved from the active-request map with the
        retained last-request fallback used by the tool event emitters; a
        thread that never ran a request in this session sends a null id. Frame
        fields are exactly ``type``, ``request_id``, ``thread_id`` and
        ``path``. On a write failure the frame is logged and dropped.

        Args:
            thread_id: Thread that requested the file.
            path: Absolute path of the file to display.
        """
        if not self._show_file_enabled:
            return
        request_id = self._active_requests.get(thread_id)
        if request_id is None:
            request_id = self._last_requests.get(thread_id)
        frame: dict[str, Any] = {
            "type": "show_file",
            "request_id": request_id,
            "thread_id": thread_id,
            "path": path,
        }
        try:
            await self._write(frame)
        except Exception:
            logger.exception("Failed to deliver a show_file frame for thread {}", thread_id)

    async def drain_show_files(self) -> None:
        """Wait until every in-flight show_file emission task has finished."""
        if self._show_file_emissions:
            await asyncio.gather(*list(self._show_file_emissions), return_exceptions=True)

    async def _emit_thread_renamed(self, thread_id: int, name: str) -> None:
        """Write one ``thread_renamed`` frame to stdout.

        The frame reports a thread's new display name. It is a non-terminal,
        thread-scoped, pure frontend-state update: like ``status``/``cwd_update``
        it never affects a request lifecycle and carries no request id. Emission
        is gated on the ``thread_renames`` capability, so v1 clients that never
        opted in see zero behavioral change. On a write failure the frame is
        logged and dropped: the update is best effort and there is no request
        id to correlate an error frame to.

        Args:
            thread_id: Thread whose display name is reported.
            name: The validated new display name.
        """
        if not self._thread_renames_enabled:
            return
        try:
            await self._write({"type": "thread_renamed", "thread_id": thread_id, "name": name})
        except Exception:
            logger.exception("Failed to deliver a thread_renamed for thread {}", thread_id)

    async def _emit_stored_thread_name(self, thread_id: int) -> None:
        """Emit the stored display name of one thread, if any.

        First-request sync for the ``thread_renames`` capability: the client
        learns the name chosen outside this session (or a previous one) before
        anything runs. A thread with no stored name — every normal
        TUI-created thread — is a silent no-op, so no frame is fabricated.
        Names that fail validation are dropped silently, mirroring the
        rename fire site.

        Args:
            thread_id: Thread whose stored display name is reported.
        """
        if not self._thread_renames_enabled:
            return
        try:
            stored = await get_thread_name(storage_id=IDE_STORAGE_ID, thread_id=thread_id)
        except Exception:
            logger.exception("Failed to resolve the stored name for thread {}", thread_id)
            return
        if stored is None:
            return
        name = stored.strip()
        if not name or len(name) > MAX_THREAD_NAME_LENGTH:
            return
        # Legacy guard: rows polluted by the old clone path hold the wire id
        # itself as the "name". That placeholder never carried information, so
        # skip it instead of letting a stale numeric string overwrite the
        # client's own title.
        if name == str(thread_id):
            return
        await self._emit_thread_renamed(thread_id, name)

    def thread_renamed(self, thread_id: int, name: str) -> None:
        """Schedule one ``thread_renamed`` frame for fire-and-forget delivery.

        Sink callback invoked by
        :data:`chibi.services.events.thread_name_events.thread_name_tracker` when
        rename code (the ``rename_thread`` tool or the hidden command) changes
        a thread's display name. Emission must never block or serialize the
        rename itself, so the task is simply left to contend for the stdout
        lock on its own.

        Args:
            thread_id: Thread whose display name changed.
            name: The validated new display name.
        """
        try:
            task = asyncio.get_running_loop().create_task(self._emit_thread_renamed(thread_id, name))
        except RuntimeError:
            logger.debug("No running loop for a thread_renamed on thread {}", thread_id)
            return
        self._thread_name_emissions.add(task)
        task.add_done_callback(self._thread_name_emissions.discard)

    async def drain_thread_name_events(self) -> None:
        """Wait until every in-flight thread_renamed emission task has finished."""
        if self._thread_name_emissions:
            await asyncio.gather(*list(self._thread_name_emissions), return_exceptions=True)

    def _spawn_attachment(self, thread_id: int, request_id: str, payload: dict[str, Any]) -> None:
        """Schedule one live ``attachment`` frame for fire-and-forget delivery.

        Sink callback supplied to the request's :class:`StdioInterface` when
        the client declared the ``media`` capability. Emission must never
        block or serialize media tool execution, so the task is simply left
        to contend for the stdout lock on its own.

        Args:
            thread_id: Thread the request runs on.
            request_id: Identifier of the request producing the media.
            payload: The attachment frame body.
        """
        try:
            task = asyncio.get_running_loop().create_task(self._emit_attachment_frame(thread_id, request_id, payload))
        except RuntimeError:
            logger.debug("No running loop for an attachment frame on thread {}", thread_id)
            return
        self._attachment_emissions.add(task)
        task.add_done_callback(self._attachment_emissions.discard)

    async def _emit_attachment_frame(self, thread_id: int, request_id: str | None, payload: dict[str, Any]) -> None:
        """Write one ``attachment`` frame to stdout.

        The frame is a non-terminal, thread-scoped live-push notification:
        like ``tool_event`` it carries the owning ``request_id`` for
        interactive turns, which is null for scheduled and background turns
        (correlation then happens by ``thread_id``). The ``message_id`` is
        null in v1: the assistant message carrying the attachment metadata
        is persisted after the turn completes. Emission is gated on the
        ``media`` capability, so v1 clients that never opted in see zero
        behavioral change. On a write failure the frame is logged and
        dropped, mirroring the background message policy.

        Args:
            thread_id: Thread the media was produced on.
            request_id: Owning request id, or None for scheduled and
                background turns.
            payload: The attachment frame body.
        """
        if not self._media_enabled:
            return
        frame: dict[str, Any] = {
            "type": "attachment",
            "request_id": request_id,
            "thread_id": thread_id,
            "message_id": None,
            **payload,
        }
        try:
            await self._write(frame)
        except Exception:
            logger.exception("Failed to deliver an attachment frame for thread {}", thread_id)

    async def _emit_scheduler_attachment(self, thread_id: int, payload: dict[str, Any]) -> None:
        """Deliver one scheduled-job attachment as an unsolicited frame.

        Session-level delivery sink registered at handshake for
        :class:`chibi.interfaces.scheduler_interface.StdioSchedulerInterface`
        when the client declared the ``media`` capability. The frame mirrors
        the background-message machinery: capability-gated (the registration
        already implies ``media``), gated on ``background_messages`` like
        every other unsolicited frame, skipped for threads unknown to the
        current session (stale-thread policy), and serialized on the stdout
        lock. The ``request_id`` is null: a scheduled job runs outside any
        request context. The job itself still ran; the media is persisted on
        the turn's message either way.

        Args:
            thread_id: Payload thread the job is bound to.
            payload: The attachment frame body.
        """
        if not self._background_messages_enabled:
            logger.debug(
                "Dropping scheduled job attachment for thread {}: client did not declare background_messages",
                thread_id,
            )
            return
        if thread_id not in self._session_threads:
            logger.info(
                "Skipping scheduled job attachment delivery for thread {}: "
                "the thread does not exist in the current session.",
                thread_id,
            )
            return
        await self._emit_attachment_frame(thread_id, None, payload)

    async def drain_attachments(self) -> None:
        """Wait until every in-flight attachment emission task has finished."""
        if self._attachment_emissions:
            await asyncio.gather(*list(self._attachment_emissions), return_exceptions=True)

    async def _emit_models_result(self, request_id: str, thread_id: int) -> None:
        """Write one ``models_result`` frame answering a ``models`` request.

        The listing is the one ``/model`` renders, in the same order, with
        the active-selection marker turned into the ``active`` flag.
        ``default`` is the account-level fallback (the configured default
        provider, then the first chat-ready provider), never the thread
        override: it answers what a fresh thread would run on, and it is
        null unless the resolved model string is usable. A listing failure
        answers the request with an error frame rather than an empty list,
        so the client can tell an outage from "no models available". An
        empty listing with no provider configured at all carries an
        explicit ``cause`` of ``no_providers_configured``.

        Args:
            request_id: Identifier of the ``models`` request being answered.
            thread_id: Thread the ``active`` flag is computed for.
        """
        from chibi.services.providers import RegisteredProviders

        try:
            models = await get_models_available(user_id=IDE_STORAGE_ID, thread_id=thread_id)
            default_selection = await get_default_chat_model(user_id=IDE_STORAGE_ID)
        except ModelsUnavailableError:
            logger.exception("Failed to list models for thread {}", thread_id)
            # Every registered provider was attempted and failed on a total
            # listing outage, so the registry size is the failed count.
            await self._error(
                "request_failed",
                "The model listing is not available right now.",
                request_id,
                failed_providers=len(RegisteredProviders.available),
            )
            return
        except Exception:
            logger.exception("Failed to list models for thread {}", thread_id)
            await self._error("request_failed", "The model listing is not available right now.", request_id)
            return
        default: dict[str, str] | None = None
        if default_selection is not None and (default_selection[1] or "").strip():
            default = {"provider": default_selection[0], "model": default_selection[1]}
        frame: dict[str, Any] = {
            "type": "models_result",
            "request_id": request_id,
            "models": [_models_result_entry(model) for model in models],
            "default": default,
        }
        if not models and not RegisteredProviders.available:
            frame["cause"] = "no_providers_configured"
        await self._write(frame)

    async def _emit_delta(self, request_id: str, thread_id: int, text: str) -> None:
        """Append one live response chunk to the request's delta buffer.

        The chunk is buffered per request and flushed to the wire either
        once the coalescing interval has elapsed since the last flush, once
        the buffered text reaches the character threshold, or from the
        trailing flush timer — whichever happens first. Emission is gated
        on the ``streaming`` capability: clients that never declared it
        never see ``delta`` frames. Chunks for a request that has already
        been retired (dropped before a terminal frame) are discarded.

        Args:
            request_id: Identifier of the request the chunk belongs to.
            thread_id: Thread the request runs on.
            text: The partial text chunk to buffer.
        """
        if not self._streaming_enabled or request_id not in self._delta_requests:
            return
        self._delta_buffers.setdefault(request_id, []).append(text)
        loop = asyncio.get_running_loop()
        now = loop.time()
        last = self._delta_last_flush.get(request_id, now)
        elapsed = now - last
        chars = sum(len(chunk) for chunk in self._delta_buffers[request_id])
        if chars >= DELTA_FLUSH_CHARS or elapsed >= DELTA_FLUSH_INTERVAL:
            self._cancel_delta_timer(request_id)
            await self._flush_delta(request_id)
        elif request_id not in self._delta_timers:
            self._delta_timers[request_id] = loop.create_task(
                self._delta_timer_flush(request_id, DELTA_FLUSH_INTERVAL - elapsed)
            )

    async def _delta_timer_flush(self, request_id: str, delay: float) -> None:
        """Flush a request's delta buffer once the coalescing interval elapses.

        Args:
            request_id: Identifier of the request whose buffer is flushed.
            delay: Seconds to wait before the flush.
        """
        try:
            await asyncio.sleep(delay)
            self._delta_timers.pop(request_id, None)
            await self._flush_delta(request_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to deliver a delta frame for request {}", request_id)

    def _cancel_delta_timer(self, request_id: str) -> None:
        """Cancel the pending flush timer of a request, if any.

        Args:
            request_id: Identifier of the request whose timer is cancelled.
        """
        timer = self._delta_timers.pop(request_id, None)
        if timer is not None and not timer.done():
            timer.cancel()

    async def _flush_delta(self, request_id: str) -> None:
        """Write one ``delta`` frame with the request's buffered chunks.

        The per-request flush lock serializes flushes so the joined chunks
        keep their arrival order on the wire even when an inline flush and
        the trailing timer contend. An empty buffer is a no-op: the write
        then already happened or was dropped.

        Args:
            request_id: Identifier of the request whose buffer is flushed.
        """
        lock = self._delta_flush_locks.setdefault(request_id, asyncio.Lock())
        async with lock:
            chunks = self._delta_buffers.pop(request_id, None)
            if not chunks:
                return
            thread_id = self._delta_requests.get(request_id)
            if thread_id is None:
                return
            text = "".join(chunks)
            await self._write({"type": "delta", "request_id": request_id, "thread_id": thread_id, "text": text})
            self._delta_last_flush[request_id] = asyncio.get_running_loop().time()

    async def drain_deltas(self) -> None:
        """Flush every pending delta buffer before a terminal frame.

        Awaited next to the subagent-event and cwd-update drains so the
        FIFO stdout pipe keeps deltas strictly ahead of the ``result``
        frame; a pending flush timer would otherwise be able to fire after
        the terminal write.
        """
        for request_id in list(self._delta_buffers):
            self._cancel_delta_timer(request_id)
            await self._flush_delta(request_id)

    def _drop_deltas(self, request_id: str) -> None:
        """Retire a request's delta state and close its emission gate.

        Called before ``error``/``cancelled`` frames and on request
        teardown: the flush timer is cancelled, the buffer is dropped
        without a write, and the request is removed from the emission gate
        so a late ``send_delta`` from a background continuation is a no-op.

        Args:
            request_id: Identifier of the request whose deltas are dropped.
        """
        self._cancel_delta_timer(request_id)
        self._delta_buffers.pop(request_id, None)
        self._delta_last_flush.pop(request_id, None)
        self._delta_flush_locks.pop(request_id, None)
        self._delta_requests.pop(request_id, None)

    async def emit_rate_limited(self, message: str, retry_after: int, request_id: str | None = None) -> None:
        """Emit a canonical rate-limited error frame with a retry hint.

        Args:
            message: Human-readable reason for the rate limit.
            retry_after: Seconds the client should wait before retrying.
            request_id: Correlated request id, if any.
        """
        await self._error("rate_limited", message, request_id, retry_after=retry_after)

    async def _read_line(self) -> str:
        """Read one stdin line without blocking the event loop."""
        return await asyncio.to_thread(sys.stdin.readline)

    @staticmethod
    def _valid_request(message: dict[str, Any]) -> bool:
        """Validate required request fields and their basic types."""
        selection = message.get("selection")
        if selection is not None:
            if not isinstance(selection, dict):
                return False
            if "start" in selection or "end" in selection:
                return False
            if not isinstance(selection.get("start_line"), int) or selection["start_line"] < 0:
                return False
            if not isinstance(selection.get("end_line"), int) or selection["end_line"] < 0:
                return False
            text = selection.get("text")
            if text is not None and not isinstance(text, str):
                return False
        prompt = message.get("prompt")
        if not isinstance(prompt, str):
            return False
        if not prompt.strip():
            # An empty prompt is valid only for an attachment turn: the files
            # carry the request (a desktop image-only message mirrors the
            # caption-less Telegram photo). Shape is re-validated in
            # _run_request, so a truthy placeholder is enough here.
            attachments = message.get("attachments")
            if not (isinstance(attachments, list) and attachments):
                return False
        return (
            isinstance(message.get("request_id"), str)
            and bool(message["request_id"])
            and isinstance(message.get("thread_id"), int)
            and message["thread_id"] >= 0
            and isinstance(message.get("workspace_root"), str)
            and isinstance(message.get("active_file"), (str, type(None)))
            and isinstance(message.get("selection"), (dict, type(None)))
            and isinstance(message.get("cursor_position"), (dict, type(None)))
            and isinstance(message.get("language_id"), (str, type(None)))
            and isinstance(message.get("model"), (str, type(None)))
        )

    async def _handle_new_thread_with_current_context(
        self, interface: StdioInterface, args: str, responses: list[str]
    ) -> None:
        """Clone a source thread's history into the request's (new) thread.

        The request frame arrives on the destination thread's identity (the
        client minted the new thread id, mirroring how /reset arrives on the
        thread it resets); the source thread id is taken from the command
        arguments: ``/new_thread_with_current_context <source_thread_id> [name]``.
        The clone re-keys the source conversation onto the destination bucket
        via :func:`chibi.services.user.clone_thread_messages`, which also
        registers the thread name.

        Args:
            interface: Request-local interface bound to the destination thread.
            args: Raw command arguments (source thread id and optional name).
            responses: Accumulated response lines for the result frame.
        """
        parts = args.split(maxsplit=1)
        raw_source = parts[0] if parts else ""
        name = parts[1].strip() if len(parts) > 1 else ""

        source = int(raw_source) if raw_source.isascii() and raw_source.isdigit() else None
        if source is None or source < 0:
            interface.error_code = "invalid_argument"
            interface.error_message = (
                f"Invalid source thread id: {raw_source!r}. "
                "Usage: /new_thread_with_current_context <source_thread_id> [name]"
            )
            return
        if self._thread_requests.get(source, 0) > 0:
            interface.error_code = "invalid_argument"
            interface.error_message = f"Source thread {source} is busy. Wait for it to finish before cloning."
            return
        if source in self._active_clones:
            interface.error_code = "invalid_argument"
            interface.error_message = f"A clone of thread {source} is already in progress."
            return

        self._active_clones.add(source)
        try:
            try:
                source_history = await _get_thread_messages(storage_id=IDE_STORAGE_ID, thread_id=source)
                if not source_history:
                    interface.error_code = "invalid_argument"
                    interface.error_message = f"Source thread {source} has no message history to clone."
                    return
                destination_history = await _get_thread_messages(
                    storage_id=IDE_STORAGE_ID, thread_id=interface.thread_id
                )
                if destination_history:
                    interface.error_code = "invalid_argument"
                    interface.error_message = (
                        f"Destination thread {interface.thread_id} already has message history. "
                        "Clone into an empty thread instead."
                    )
                    return
                cloned_messages = await clone_thread_messages(
                    storage_id=IDE_STORAGE_ID,
                    old_thread_id=source,
                    new_thread_id=interface.thread_id,
                    name=name or None,
                )
            except StorageError as exc:
                logger.exception("IDE thread clone failed")
                interface.error_code = "request_failed"
                interface.error_message = f"Failed to clone thread {source}: {exc.detail}"
                return
            except Exception:
                logger.exception("IDE thread clone failed")
                interface.error_code = "request_failed"
                interface.error_message = (
                    f"Failed to clone thread {source}. Check the Chibi output channel for details."
                )
                return
        finally:
            self._active_clones.discard(source)

        # The clone produces a thread whose conversation is a copy of the
        # source's: any cached prompt size for the destination key must not
        # survive (a fresh destination has no cache entry, but the helper is
        # the single invalidation entry point for every history-replacing
        # path and is a no-op when nothing is cached).
        UsageCacheStore().invalidate(user_id=IDE_STORAGE_ID, thread_id=interface.thread_id)

        # The clone copies the source thread's working-directory override
        # onto the destination thread (clone_thread_messages); report the
        # destination thread's effective cwd so the client's status line
        # reflects the inherited directory immediately.
        await self._emit_cwd_update(interface.thread_id)

        responses.append(
            f"✅ Thread cloned: {name or str(interface.thread_id)} (ID: {interface.thread_id}). "
            f"{cloned_messages} messages copied."
        )

    async def _handle_rename_thread(self, interface: StdioInterface, args: str, responses: list[str]) -> None:
        """Rename the request's thread to the name given in the command arguments.

        The hidden command lets the client push a user rename to the backend
        (the TUI applies the title locally and fires this for persistence and
        uniform semantics). The name is the raw command remainder trimmed;
        it must be non-empty and single-line. Over-long names are truncated
        to :data:`MAX_THREAD_NAME_LENGTH` (the chosen behaviour, matching the
        ``rename_thread`` tool). The rename goes through
        :meth:`StdioInterface.rename_thread`, so persistence and the
        ``thread_renamed`` echo share the single fire site with every other
        rename path; the drain-before-result ordering in ``_run_request``
        keeps the echo ahead of this command's ``result`` frame.

        Args:
            interface: Request-local interface bound to the renamed thread.
            args: Raw command arguments (the new thread name).
            responses: Accumulated response lines for the result frame.
        """
        name = args.strip()
        if not name or "\n" in name:
            interface.error_code = "invalid_argument"
            interface.error_message = "Please provide a non-empty single-line name: /rename_thread <name>"
            return
        name = name[:MAX_THREAD_NAME_LENGTH]
        renamed = await interface.rename_thread(name)
        if not renamed:
            interface.error_code = "invalid_argument"
            interface.error_message = "The name was rejected: it is empty or longer than 128 characters."
            return
        responses.append(f"✅ Thread renamed: {name} (ID: {interface.thread_id}).")

    async def _run_request(self, message: dict[str, Any]) -> None:
        """Route and complete one request."""
        request_id = message["request_id"]
        thread_id = message["thread_id"]
        prompt = message["prompt"].strip()
        # User uploads are untrusted input: every supplied path is validated
        # (canonicalized, uploads-root prefix assert, symlink rejection, size
        # and mime caps) and renamed to a backend-minted uuid name before the
        # turn starts. A rejected upload fails the request before anything
        # runs.
        uploaded_attachments: list[AttachmentMeta] | None = None
        raw_attachments = message.get("attachments")
        if raw_attachments is not None:
            if not isinstance(raw_attachments, list) or not all(isinstance(item, dict) for item in raw_attachments):
                await self._error("malformed_request", "attachments must be a list of attachment objects.", request_id)
                return
            try:
                ensure_attachments_capacity(None, len(raw_attachments))
                uploaded_attachments = [
                    validate_upload(
                        path=item["path"],
                        storage_id=str(IDE_STORAGE_ID),
                        thread_id=thread_id,
                        filename=item.get("filename"),
                        mime_type=item.get("mime_type"),
                    )
                    for item in raw_attachments
                ]
            except AttachmentValidationError as exc:
                await self._error("invalid_argument", f"Attachment rejected: {exc}", request_id)
                return
            except (KeyError, TypeError) as exc:
                await self._error(
                    "malformed_request",
                    f"Each attachment requires a string path: {exc}",
                    request_id,
                )
                return
        # The thread has been seen in this session: scheduler jobs bound to it
        # are deliverable (stale-thread policy in _emit_scheduler_message).
        self._session_threads.add(thread_id)
        responses: list[str] = []
        background_emit = self._emit_background_message if self._background_messages_enabled else None
        delta_emit = None
        if self._streaming_enabled:
            self._delta_requests[request_id] = thread_id
            delta_emit = functools.partial(self._emit_delta, request_id, thread_id)
        attachment_emit = None
        if self._media_enabled:
            attachment_emit = functools.partial(self._spawn_attachment, thread_id, request_id)
        interface = StdioInterface(
            thread_id,
            prompt,
            message,
            responses.append,
            background_emit=background_emit,
            delta_emit=delta_emit,
            attachment_emit=attachment_emit,
            supports_file_viewer=self._show_file_enabled,
        )
        interface.uploaded_attachments = uploaded_attachments
        self.begin_request(thread_id, request_id)
        await self._write({"type": "status", "request_id": request_id, "state": "running"})
        if self._cwd_updates_enabled and thread_id not in self._cwd_emitted_threads:
            # First request on this thread: sync the client with the thread's
            # current effective cwd before anything runs (covers the initial
            # status-line display and re-syncs after a Result-time change).
            self._cwd_emitted_threads.add(thread_id)
            await self._emit_cwd_update(thread_id)
        if self._thread_renames_enabled and thread_id not in self._thread_name_emitted_threads:
            # First request on this thread: sync the client with the thread's
            # stored display name before anything runs. A no-op when no name
            # is stored (normal TUI-created threads have none); a rename made
            # in this or a previous session converges the client's title
            # (backend wins, last-writer-wins on later renames).
            self._thread_name_emitted_threads.add(thread_id)
            await self._emit_stored_thread_name(thread_id)
        try:
            requested_model = message.get("model")
            if isinstance(requested_model, str) and requested_model:
                # A request-level selection is applied before anything runs, so an
                # unknown model fails the request; the /model confirmation text is
                # not part of the answer it produces.
                models = await get_models_available(user_id=IDE_STORAGE_ID, thread_id=thread_id)
                await _apply_model_selection(interface=interface, models=models, selection=requested_model)
                if interface.error_code is not None:
                    self._drop_deltas(request_id)
                    await self._error(interface.error_code, interface.error_message or "Request failed.", request_id)
                    return
            # Describe-then-reference vision for image uploads (the Telegram
            # photo-branch mirror): the caption JSON is staged on the
            # interface before the turn runs. Describe failures degrade
            # silently inside the helper, so this never fails the request.
            if uploaded_attachments:
                await handle_upload_vision(interface=interface, attachments=uploaded_attachments, prompt=prompt)
            if prompt.startswith("/"):
                parts = prompt.split(maxsplit=1)
                command, args = parts[0].lower(), parts[1] if len(parts) > 1 else ""
                if command == "/help":
                    responses.append("Available commands: " + ", ".join(COMMANDS))
                elif command == "/reset":
                    await handle_reset(interface=interface)
                elif command == "/stop":
                    await handle_stop(interface=interface)
                elif command == "/new_thread_with_current_context":
                    await self._handle_new_thread_with_current_context(
                        interface=interface, args=args, responses=responses
                    )
                elif command == "/rename_thread":
                    await self._handle_rename_thread(interface=interface, args=args, responses=responses)
                elif command == "/imagine":
                    if not args:
                        raise ValueError("Please provide a prompt: /imagine <description>")
                    await handle_image_generation(prompt=args, interface=interface)
                elif command == "/info":
                    models = await get_models_available(user_id=IDE_STORAGE_ID, thread_id=thread_id)
                    active = next((model.display_name for model in models if "🟢" in model.display_name), "N/A")
                    user_info = await get_info(user_id=IDE_STORAGE_ID)
                    responses.append(f"User ID: {IDE_STORAGE_ID}\nActive model: {active}\nUser info: {user_info}")
                elif command == "/model":
                    models = await get_models_available(user_id=IDE_STORAGE_ID, thread_id=thread_id)
                    responses.extend(await _apply_model_selection(interface=interface, models=models, selection=args))
                else:
                    # Unmatched slash-prefixed prompt: treat as a plain user prompt.
                    await handle_user_prompt(interface=interface)
            else:
                await handle_user_prompt(interface=interface)
            content = "\n".join(responses)
            if interface.error_code is not None:
                self._drop_deltas(request_id)
                await self._error(interface.error_code, interface.error_message or "Request failed.", request_id)
                return
            result: dict[str, Any] = {"type": "result", "request_id": request_id, "content": content}
            if interface.response_model is not None and interface.response_provider is not None:
                result["model"] = interface.response_model
                result["provider"] = interface.response_provider
            usage_payload = build_usage_payload(
                usage=interface.response_usage, provider=interface.response_provider, model=interface.response_model
            )
            if usage_payload is not None:
                result["usage"] = usage_payload
            # Private CoT stays off the wire on a hidden turn (task 5 PM
            # ruling): the client discards the whole result frame anyway, so
            # sending the reasoning it contains is a leak waiting for a
            # client change.
            if self._thoughts_enabled and interface.response_thoughts and interface.response_visibility != "hidden":
                thoughts = _cap_thoughts(interface.response_thoughts)
                logger.debug("attaching LLM thoughts to result frame bytes={}", len(thoughts.encode("utf-8")))
                result["thoughts"] = thoughts
            # Let in-flight lifecycle events reach the wire first, then seal
            # the counters: a drained state can no longer emit after this
            # result frame, while a state that still counts background
            # subagents is retained by end_request and keeps emitting until
            # it drains. The drain is skipped when a kill is already pending
            # on this task: suspending here would turn a completed /reset or
            # /stop into a cancelled error frame, which v1 clients never saw.
            current_task = asyncio.current_task()
            if current_task is None or current_task.cancelling() == 0:
                await self.drain_subagent_events()
                await self.drain_cwd_updates()
                await self.drain_thread_name_events()
                await self.drain_attachments()
                await self.drain_deltas()
            self._drop_deltas(request_id)
            self.seal_request(thread_id, request_id)
            await self._write(result)
        except asyncio.CancelledError:
            self._drop_deltas(request_id)
            self.seal_request(thread_id, request_id)
            await self._error("cancelled", "Request cancelled.", request_id)
            raise
        except StorageError as exc:
            logger.exception("IDE request failed")
            self._drop_deltas(request_id)
            self.seal_request(thread_id, request_id)
            await self._error(
                "request_failed",
                exc.detail,
                request_id,
                cause="StorageError",
            )
        except ConfigurationError as exc:
            logger.exception("IDE request failed")
            self._drop_deltas(request_id)
            self.seal_request(thread_id, request_id)
            await self._error(
                "request_failed",
                exc.detail,
                request_id,
                cause="ConfigurationError",
            )
        except Exception as exc:
            logger.exception("IDE request failed")
            self._drop_deltas(request_id)
            self.seal_request(thread_id, request_id)
            await self._error(
                "request_failed",
                "The backend could not complete this request. Check the Chibi output channel for details, "
                "then verify storage and provider configuration.",
                request_id,
                cause=type(exc).__name__,
            )
        finally:
            self.end_request(thread_id, request_id)
            interface.mark_closed()
            self._drop_deltas(request_id)
            self._tasks.pop(request_id, None)
            remaining = self._thread_requests.get(thread_id, 1) - 1
            if remaining <= 0:
                self._thread_requests.pop(thread_id, None)
            else:
                self._thread_requests[thread_id] = remaining

    async def _handle_message(self, message: Any) -> None:
        """Validate and dispatch one decoded protocol message."""
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            await self._error("malformed_request", "Message must be a JSON object with a type.")
            return
        message_type = message["type"]
        request_id = message.get("request_id") if isinstance(message.get("request_id"), str) else None
        if message_type == "initialize":
            if self._initialized or not isinstance(message.get("protocol_version"), int):
                await self._error("malformed_request", "Invalid initialize message.")
            elif message["protocol_version"] != PROTOCOL_VERSION:
                await self._error(
                    "unsupported_protocol_version",
                    f"Unsupported protocol version: {message['protocol_version']}.",
                    None,
                    server_protocol_version=PROTOCOL_VERSION,
                )
                self._stopping = True
                self.exit_code = 1
            else:
                raw_client = message.get("client")
                client = raw_client if isinstance(raw_client, dict) else {}
                raw_name = client.get("name")
                raw_version = client.get("version")
                self.client_name = raw_name if isinstance(raw_name, str) else None
                self.client_version = raw_version if isinstance(raw_version, str) else None
                raw_capabilities = message.get("capabilities")
                capabilities = raw_capabilities if isinstance(raw_capabilities, dict) else {}
                self._background_messages_enabled = capabilities.get("background_messages") is True
                if self._background_messages_enabled:
                    logger.debug("client declared the background_messages capability")
                self._thoughts_enabled = capabilities.get("thoughts") is True
                if self._thoughts_enabled:
                    logger.debug("client declared the thoughts capability")
                self._subagent_events_enabled = capabilities.get("subagents") is True
                subagent_tracker.set_sink(self if self._subagent_events_enabled else None)
                if self._subagent_events_enabled:
                    logger.debug("client declared the subagents capability")
                self._tool_events_enabled = capabilities.get("tool_events") is True
                tool_event_tracker.set_sink(self if self._tool_events_enabled else None)
                if self._tool_events_enabled:
                    logger.debug("client declared the tool_events capability")
                self._cwd_updates_enabled = capabilities.get("cwd_updates") is True
                cwd_tracker.set_sink(self if self._cwd_updates_enabled else None)
                if self._cwd_updates_enabled:
                    logger.debug("client declared the cwd_updates capability")
                self._thread_renames_enabled = capabilities.get("thread_renames") is True
                thread_name_tracker.set_sink(self if self._thread_renames_enabled else None)
                if self._thread_renames_enabled:
                    logger.debug("client declared the thread_renames capability")
                self._streaming_enabled = capabilities.get("streaming") is True
                if self._streaming_enabled:
                    logger.debug("client declared the streaming capability")
                self._media_enabled = capabilities.get("media") is True
                if self._media_enabled:
                    logger.debug("client declared the media capability")
                self._show_file_enabled = capabilities.get("file_viewer") is True
                show_file_tracker.set_sink(self if self._show_file_enabled else None)
                if self._show_file_enabled:
                    logger.debug("client declared the file_viewer capability")
                # Session-level scheduler delivery sink: registered at handshake
                # so fired scheduler jobs (self/notify/failure) can reach this
                # client as message frames outside any request context. The
                # emitter itself enforces the background_messages capability.
                set_stdio_delivery_emitter(self._emit_scheduler_message)
                # Attachment delivery for scheduled turns rides the same
                # session-level machinery; registered only when the client
                # declared the media capability.
                set_stdio_attachment_emitter(self._emit_scheduler_attachment if self._media_enabled else None)
                logger.info(
                    "client_handshake name={} version={} protocol_version={}",
                    self.client_name or "<unknown>",
                    self.client_version or "<unknown>",
                    message["protocol_version"],
                )
                self._initialized = True
                await self._write(
                    {
                        "type": "ready",
                        "protocol_version": PROTOCOL_VERSION,
                        "server": {"name": "chibi", "version": "1.0.0"},
                        "capabilities": {"commands": COMMANDS, "models": True, "media": True},
                    }
                )
        elif message_type == "request":
            if not self._initialized:
                await self._error("not_initialized", "Not initialized.", request_id)
            elif not self._valid_request(message):
                await self._error("malformed_request", "Missing required request fields.", request_id)
            elif request_id in self._tasks:
                await self._error("malformed_request", "request_id is already in use.", request_id)
            elif (message["prompt"].strip().split(maxsplit=1) or [""])[0].lower() in ("/quit", "/exit"):
                await self._write({"type": "status", "request_id": request_id, "state": "running"})
                await self._write({"type": "result", "request_id": request_id, "content": "Bye!"})
                self._stopping = True
            else:
                assert request_id is not None
                thread_id = message["thread_id"]
                contended = self._thread_requests.get(thread_id, 0) > 0
                self._thread_requests[thread_id] = self._thread_requests.get(thread_id, 0) + 1
                if contended:
                    await self._write({"type": "status", "request_id": request_id, "state": "queued"})
                task = task_manager.run_task(
                    coro=self._run_request(message), user_id=IDE_STORAGE_ID, thread_id=thread_id
                )
                if task is None:
                    self._thread_requests[thread_id] -= 1
                    await self._error("request_failed", "Transport is shutting down.", request_id)
                    return
                self._tasks[request_id] = task
        elif message_type == "cancel":
            if not self._initialized:
                await self._error("not_initialized", "Not initialized.", request_id)
            elif request_id is None or request_id not in self._tasks:
                await self._error("unknown_request", "Unknown request id.", request_id)
            else:
                self._tasks[request_id].cancel()
        elif message_type == "get_cwd":
            if not self._initialized:
                await self._error("not_initialized", "Not initialized.", request_id)
            elif not self._cwd_updates_enabled:
                # Clients that never opted in get the same treatment as any
                # other unknown frame: old backends reject it, so a paired
                # old client must not expect an answer either.
                await self._error("unknown_message", f"Unknown message type: {message_type}.", request_id)
            elif not isinstance(message.get("thread_id"), int) or message["thread_id"] < 0:
                await self._error("malformed_request", "get_cwd requires a non-negative integer thread_id.", request_id)
            else:
                await self._emit_cwd_update(message["thread_id"])
        elif message_type == "get_attachments":
            if not self._initialized:
                await self._error("not_initialized", "Not initialized.", request_id)
            elif not self._media_enabled:
                # Clients that never opted in get the same treatment as any
                # other unknown frame: old backends reject it, so a paired
                # old client must not expect an answer either.
                await self._error("unknown_message", f"Unknown message type: {message_type}.", request_id)
            elif not isinstance(message.get("thread_id"), int) or message["thread_id"] < 0:
                await self._error(
                    "malformed_request", "get_attachments requires a non-negative integer thread_id.", request_id
                )
            else:
                try:
                    entries = await _get_thread_attachments(storage_id=IDE_STORAGE_ID, thread_id=message["thread_id"])
                except Exception:
                    logger.exception("Failed to collect attachments for thread {}", message["thread_id"])
                    await self._error(
                        "request_failed",
                        "The attachment history is not available right now.",
                        request_id,
                    )
                    return
                await self._write(
                    {
                        "type": "attachments_result",
                        "request_id": request_id,
                        "thread_id": message["thread_id"],
                        "attachments": entries,
                    }
                )
        elif message_type == "models":
            if not self._initialized:
                await self._error("not_initialized", "Not initialized.", request_id)
            elif not request_id:
                await self._error("malformed_request", "models requires a non-empty string request_id.", None)
            elif not isinstance(message.get("thread_id", 0), int) or message.get("thread_id", 0) < 0:
                await self._error("malformed_request", "models requires a non-negative integer thread_id.", request_id)
            else:
                await self._emit_models_result(request_id, int(message.get("thread_id", 0)))
        elif message_type == "shutdown":
            self._stopping = True
        else:
            await self._error("unknown_message", f"Unknown message type: {message_type}.", request_id)

    async def _start_scheduler(self) -> None:
        """Start the stdio scheduler and register its lifecycle jobs.

        Mirrors the Telegram ``post_init`` pattern: start the scheduler, register
        the semantic memory retention cleanup and recover persisted agent jobs.
        A no-op when the scheduler tool is disabled — stdio sessions then run
        without any scheduler at all.
        """
        if not application_settings.scheduler_tool_enabled:
            logger.info("Scheduler tool disabled: stdio scheduler not started.")
            return
        scheduler = get_stdio_scheduler()
        scheduler.start()
        register_retention_cleanup_job(scheduler)
        await recover_agent_jobs(scheduler)
        self._scheduler = scheduler
        self._scheduler_started = True

    async def _shutdown_scheduler(self) -> None:
        """Stop the stdio scheduler before the task manager shuts down.

        Idempotent: safe to call when the scheduler was never started (disabled
        gate or a failed startup) and guards against double shutdown.
        """
        scheduler = self._scheduler
        if scheduler is None or not self._scheduler_started:
            return
        self._scheduler_started = False
        if scheduler.state != STATE_STOPPED:
            scheduler.shutdown(wait=False)
            # AsyncIOScheduler defers its state transition through
            # ``loop.call_soon``; yield one tick so the scheduler is fully
            # stopped before the task manager is shut down.
            await asyncio.sleep(0)

    async def run(self) -> int:
        """Run until shutdown or stdin EOF, then clean up in-flight work."""
        from chibi.config.logging import use_stderr_logging

        # stdout is the JSONL protocol channel; loguru must never write there.
        use_stderr_logging()
        try:
            await self._start_scheduler()
            while not self._stopping:
                line = await self._read_line()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError:
                    await self._error("malformed_request", "Input is not valid JSON.")
                    continue
                await self._handle_message(decoded)
        finally:
            self._stopping = True
            subagent_tracker.release(self)
            tool_event_tracker.release(self)
            cwd_tracker.release(self)
            thread_name_tracker.release(self)
            show_file_tracker.release(self)
            clear_stdio_delivery_emitter()
            clear_stdio_attachment_emitter()
            await self._shutdown_scheduler()
            await task_manager.shutdown()
        return self.exit_code
