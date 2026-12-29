"""Runtime show-file requests for IDE stdio clients.

Deep code (the ``show_file`` tool) knows nothing about the IDE transport,
yet it is the code that asks the client to display a file in its viewer
pane. The tracker is the tiny bridge between the two: the stdio runner
registers itself as the active sink when the client supports file viewing,
and every show request is awaited against that sink so the tool learns
whether the file was actually displayed. Without a sink (every non-IDE
runner) the request fails, which the tool turns into a clear error.
"""

from __future__ import annotations

from typing import Protocol

from loguru import logger

from chibi.utils.app import SingletonMeta


class ShowFileEventSink(Protocol):
    """Structural interface the IDE stdio runner exposes to the tracker."""

    async def show_file(self, thread_id: int, path: str) -> None:
        """Ask the client to display a file in its viewer pane.

        Args:
            thread_id: The thread that requested the file.
            path: Absolute path of an existing file.

        Raises:
            Exception: If the request could not be written to the client.
        """
        ...


class ShowFileEventTracker(metaclass=SingletonMeta):
    """Routes show-file requests from tool code to the active session sink."""

    def __init__(self) -> None:
        """Initialize the sink slot once (the metaclass may re-enter __init__)."""
        if not hasattr(self, "_sink"):
            self._sink: ShowFileEventSink | None = None

    def set_sink(self, sink: ShowFileEventSink | None) -> None:
        """Bind or clear the sink that receives show-file requests.

        Args:
            sink: The active session's sink, or None when no session supports viewing.
        """
        self._sink = sink

    def release(self, sink: ShowFileEventSink) -> None:
        """Clear the sink only when the given session still owns the slot.

        Args:
            sink: The sink that wants to unregister itself.
        """
        if self._sink is sink:
            self._sink = None

    async def show_file(self, thread_id: int, path: str) -> bool:
        """Forward a show-file request to the active sink and await the write.

        Args:
            thread_id: The thread that requested the file.
            path: Absolute path of an existing file.

        Returns:
            True when the sink accepted the request, False when no sink is bound
            or the write raised.
        """
        sink = self._sink
        if sink is None:
            return False
        try:
            await sink.show_file(thread_id, path)
        except Exception as e:
            logger.warning(f"Failed to deliver show_file request for thread #{thread_id}: {e}")
            return False
        return True


show_file_tracker = ShowFileEventTracker()
