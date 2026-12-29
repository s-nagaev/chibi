"""In-memory registry of running subagents, scoped per thread.

The registry is the single queryable source of truth for ``delegate_task``
invocations: which subagents are currently running in a given thread, and how
to cancel one precisely. It is deliberately in-memory (subagent pending state
was never persisted before, so nothing new is lost on a restart) and shared:
:class:`SubagentRegistry` is a singleton holding mutable state, which is the
sanctioned shared resource of the subagent-control feature (AGENTS.md §5.2
declared scope). All state changes go through :meth:`SubagentRegistry.register`
and :meth:`SubagentRegistry.unregister`, called from
``DelegateTool.function``.

Operations are plain synchronous dict accesses without ``asyncio.Lock``:
Chibi runs each registry consumer on a single event loop, where dict
operations are atomic between awaits, and a singleton loop-bound lock would
break across pytest-asyncio test loops.
"""

import asyncio
from dataclasses import dataclass
from enum import Enum

from chibi.utils.app import SingletonMeta

PROMPT_PREVIEW_LIMIT = 150


class KillOutcome(str, Enum):
    """Result of a :meth:`SubagentRegistry.kill` attempt."""

    KILLED = "killed"
    ALREADY_FINISHED = "already_finished"
    NOT_FOUND = "not_found"


def make_prompt_preview(prompt: str, limit: int = PROMPT_PREVIEW_LIMIT) -> str:
    """Build a single-line preview of a delegation prompt.

    Newlines and other whitespace runs are collapsed to single spaces, then
    the result is truncated to ``limit`` characters.

    Args:
        prompt: The raw delegation prompt.
        limit: Maximum length of the preview.

    Returns:
        The collapsed and truncated preview string.
    """
    return " ".join(prompt.split())[:limit]


@dataclass
class SubagentRecord:
    """One running subagent delegation.

    Attributes:
        subagent_id: Unique identifier of the delegation (the same id the
            ``subagent_started``/``subagent_finished`` events carry).
        user_id: The requesting user's id, as resolved by the delegating
            tool call. Informational only: thread identity (and therefore
            visibility and kill rights) is decided by ``storage_id`` and
            ``thread_id``.
        storage_id: Session storage id of the owning thread (identity source:
            ``resolve_session_context``). Part of the thread identity key.
        thread_id: Session thread id of the owning thread. Part of the thread
            identity key.
        provider_name: LLM provider the sub-agent runs on.
        model_name: LLM model the sub-agent runs on.
        subagent_name: Optional human-readable name from the delegation call,
            empty when the caller supplied none.
        prompt_preview: Single-line preview of the delegation prompt
            (:data:`PROMPT_PREVIEW_LIMIT` characters at most).
        task: The cancellable ``asyncio.Task`` running this exact delegation.
        started_at: Wall-clock start time (``time.time()``).
    """

    subagent_id: str
    user_id: int
    storage_id: int
    thread_id: int
    provider_name: str
    model_name: str
    subagent_name: str
    prompt_preview: str
    task: asyncio.Task
    started_at: float


class SubagentRegistry(metaclass=SingletonMeta):
    """Singleton registry of running subagents keyed by ``subagent_id``.

    Shared mutable state by design (AGENTS.md §5.2 declared scope): records
    are added by ``DelegateTool.function`` right before it starts awaiting the
    delegation and removed in its ``finally`` block. All operations are
    synchronous dict accesses, atomic between awaits on a single event loop;
    no ``asyncio.Lock`` is used on purpose (see the module docstring).

    Subagents of other threads and users are invisible and untouchable: every
    thread-scoped lookup matches on ``(storage_id, thread_id)`` exactly as
    resolved by ``resolve_session_context`` for the calling session.
    """

    def __init__(self) -> None:
        """Initialize the registry."""
        if not hasattr(self, "_records"):
            self._records: dict[str, SubagentRecord] = {}

    def register(self, record: SubagentRecord) -> None:
        """Add a running subagent to the registry.

        Called synchronously right after the delegation task is created and
        before the delegating code starts awaiting it, so a record exists for
        every live delegation from the moment its task exists.

        Args:
            record: The record describing the running subagent.
        """
        self._records[record.subagent_id] = record

    def unregister(self, subagent_id: str) -> None:
        """Remove a subagent record from the registry.

        Tolerant by design: unregistering an unknown or already-removed id is
        a no-op, so the delegating tool's ``finally`` block never races with
        an earlier kill that already removed the record.

        Args:
            subagent_id: Identifier of the delegation to forget.
        """
        self._records.pop(subagent_id, None)

    def list_for_thread(self, storage_id: int, thread_id: int) -> list[SubagentRecord]:
        """List running subagents of one thread.

        Args:
            storage_id: Session storage id of the requesting thread.
            thread_id: Session thread id of the requesting thread.

        Returns:
            A snapshot list of the matching records (safe to iterate while
            the registry mutates).
        """
        return [
            record
            for record in list(self._records.values())
            if record.storage_id == storage_id and record.thread_id == thread_id
        ]

    def get_for_thread(self, storage_id: int, thread_id: int, subagent_id: str) -> SubagentRecord | None:
        """Fetch one subagent record owned by the given thread.

        Args:
            storage_id: Session storage id of the requesting thread.
            thread_id: Session thread id of the requesting thread.
            subagent_id: Identifier of the delegation to fetch.

        Returns:
            The record when it exists and belongs to this exact thread,
            ``None`` otherwise (unknown id or foreign thread).
        """
        record = self._records.get(subagent_id)
        if record is None:
            return None
        if record.storage_id != storage_id or record.thread_id != thread_id:
            return None
        return record

    def kill(self, storage_id: int, thread_id: int, subagent_id: str) -> KillOutcome:
        """Cancel one subagent owned by the given thread, fire-and-forget.

        The cancelled task is never awaited here: slow cleanup in the killed
        subagent's own ``finally`` must not block the parent's foreground
        turn. The record is unregistered before the cancellation request so
        the killed delegation's own ``finally`` (which unregisters tolerantly)
        stays a no-op.

        Args:
            storage_id: Session storage id of the requesting thread.
            thread_id: Session thread id of the requesting thread.
            subagent_id: Identifier of the delegation to kill.

        Returns:
            ``KillOutcome.NOT_FOUND`` when the id is unknown or belongs to a
            foreign thread; ``KillOutcome.ALREADY_FINISHED`` when the task had
            already completed (or finished in the instant between the
            completion check and the cancellation request, where
            ``Task.cancel()`` is a silent no-op); ``KillOutcome.KILLED`` when
            the cancellation request was delivered to a live task.
        """
        record = self.get_for_thread(storage_id=storage_id, thread_id=thread_id, subagent_id=subagent_id)
        if record is None:
            return KillOutcome.NOT_FOUND
        if record.task.done():
            self.unregister(subagent_id)
            return KillOutcome.ALREADY_FINISHED
        self.unregister(subagent_id)
        record.task.cancel()
        # A task that finished in between turns cancel() into a silent no-op
        # returning False; reporting "killed" then would be a lie.
        if record.task.done():
            return KillOutcome.ALREADY_FINISHED
        return KillOutcome.KILLED


subagent_registry = SubagentRegistry()
