"""User-interface adapter for the JSONL stdio transport."""

import inspect
import warnings
from io import BytesIO
from typing import Any, Callable

from loguru import logger
from openai.types import CompletionUsage

from chibi.constants import IDE_STORAGE_ID
from chibi.interfaces.attachment_delivery import AttachmentDeliveryMixin
from chibi.interfaces.interface import EditorContextProvider, UserInterface
from chibi.models import AttachmentMeta
from chibi.schemas.app import UsageSchema
from chibi.services.events.thread_name_events import thread_name_tracker
from chibi.services.user import purge_thread, save_thread_name

MAX_THREAD_NAME_LENGTH = 128


class StdioInterface(AttachmentDeliveryMixin, UserInterface, EditorContextProvider):
    """User-interface adapter that collects Chibi responses for one IDE request."""

    uses_uploaded_file_storage = False
    captures_llm_thoughts: bool = True

    def __init__(
        self,
        thread_id: int,
        prompt: str,
        context: dict[str, Any],
        emit: Callable[[str], Any],
        background_emit: Callable[[int, str, str | None, str | None, str | None], Any] | None = None,
        delta_emit: Callable[[str], Any] | None = None,
        attachment_emit: Callable[[dict[str, Any]], Any] | None = None,
        supports_file_viewer: bool = False,
    ) -> None:
        """Initialize an IDE request interface.

        Args:
            thread_id: Existing IDE chat thread identifier.
            prompt: User prompt for this request.
            context: Editor context supplied by the client.
            emit: Callback receiving assistant text responses.
            background_emit: Optional session-level callback delivering
                assistant text as out-of-band background message frames
                after the owning request has finished.
            delta_emit: Optional session-level callback delivering live
                response chunks as coalesced ``delta`` frames while the
                owning request is still running.
            attachment_emit: Optional callback delivering one attachment
                frame payload while the client watches the turn live; present
                only when the client declared the ``media`` capability.
            supports_file_viewer: Whether the client declared the
                ``file_viewer`` capability and can display files sent by the
                ``show_file`` tool.
        """
        self._thread_id = thread_id
        self._prompt = prompt
        self._context = context
        self._emit = emit
        self._background_emit = background_emit
        self._delta_emit = delta_emit
        self._attachment_emit = attachment_emit
        self.supports_file_viewer = supports_file_viewer
        self._uploaded_attachments: list[AttachmentMeta] | None = None
        self._caption: str | None = None
        self._closed = False
        self.streaming_enabled = delta_emit is not None
        self.delta_emitted = False
        self.response_model: str | None = None
        self.response_provider: str | None = None
        self.response_usage: UsageSchema | CompletionUsage | None = None
        self.response_thoughts: str | None = None
        # Set by handle_user_prompt via setattr for every turn (task 5):
        # "hidden" when the turn ended via ack_silently() and its thoughts
        # are private CoT that must not travel on the wire.
        self.response_visibility: str = "visible"
        self._thoughts_at_close: str | None = None
        self.error_code: str | None = None
        self.error_message: str | None = None

    def mark_closed(self) -> None:
        """Flag the owning request as finished.

        After this, assistant text delivered by background tool tasks is
        routed to the out-of-band background emitter instead of the dead
        request's response buffer. The reasoning already attached to the
        request's result frame is snapshotted so a background tool task can
        later report ONLY the reasoning its own continuation turn added.
        """
        self._closed = True
        self._thoughts_at_close = self.response_thoughts

    @property
    def is_closed(self) -> bool:
        """Report whether the owning request has already finished.

        Returns:
            True once the request this interface belongs to has produced its
            terminal frame; False while it is still running.
        """
        return self._closed

    def _continuation_thoughts(self) -> str | None:
        """Return the reasoning captured after the request closed.

        The background tool task's continuation LLM call appends its
        reasoning to the same request-local buffer via
        :meth:`send_llm_thoughts`; everything beyond the snapshot taken at
        :meth:`mark_closed` belongs to the continuation turn alone.

        Returns:
            The continuation turn's reasoning text, or None when nothing
            new was captured after the request closed.
        """
        captured = self.response_thoughts
        if not captured:
            return None
        baseline = self._thoughts_at_close
        if baseline and captured.startswith(baseline):
            delta = captured[len(baseline) :].lstrip("\n")
            return delta or None
        return captured

    @property
    def editor_context(self) -> dict[str, Any] | None:
        """Return editor context supplied with this IDE request."""
        return self._context

    @property
    def context(self) -> dict[str, Any] | None:
        """Return editor context supplied with this IDE request.

        .. deprecated::
            Use :attr:`editor_context` instead. This property remains for
            backward compatibility and will be removed in a future release.
        """
        warnings.warn(
            "StdioInterface.context is deprecated; use StdioInterface.editor_context instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.editor_context

    @property
    def chat_id(self) -> int:
        """Return the stable IDE chat identifier."""
        return IDE_STORAGE_ID

    @property
    def user_id(self) -> int:
        """Return the stable IDE storage identity."""
        return IDE_STORAGE_ID

    @property
    def storage_id(self) -> int:
        """Return the stable IDE storage identity."""
        return IDE_STORAGE_ID

    @property
    def thread_id(self) -> int:
        """Return the request's chat thread identifier."""
        return self._thread_id

    @property
    def user_data(self) -> str:
        """Return a diagnostic user description."""
        return "IDE user"

    @property
    def chat_data(self) -> str:
        """Return a diagnostic chat description."""
        return f"IDE chat, thread #{self.thread_id}"

    @property
    def attached_document(self) -> dict[str, str] | None:
        """Return no document attachment for JSONL requests."""
        return None

    @property
    def attached_document_caption(self) -> str | None:
        """Return no attachment caption for JSONL requests."""
        return None

    async def get_text_prompt(self) -> str | None:
        """Return the request prompt."""
        return self._prompt

    async def get_voice_prompt(self) -> BytesIO | None:
        """Return no voice attachment for JSONL requests."""
        return None

    async def get_caption(self) -> str | None:
        """Return the caption staged for this request, if any.

        The upload-vision path stages the caption JSON on the interface
        before the turn runs; ``handle_user_prompt`` forwards it to the
        prompt builder as the caption turn payload.
        """
        return self._caption

    def set_caption(self, caption: str) -> None:
        """Stage a caption for the current request's turn.

        Args:
            caption: The caption JSON produced by the upload-vision path.
        """
        self._caption = caption

    async def send_action_typing(self) -> None:
        """Ignore typing indicators on stdio."""

    async def send_action_uploading_photo(self) -> None:
        """Ignore upload indicators on stdio."""

    async def send_action_recording(self) -> None:
        """Ignore recording indicators on stdio."""

    async def send_reaction(self, reaction: str) -> None:
        """Ignore reactions on stdio."""

    async def delete_last_user_message(self) -> None:
        """Ignore message deletion on stdio."""

    async def send_tool_answer(self, content: str, model: str | None = None, provider: str | None = None) -> None:
        """Deliver an answer produced by a background tool task.

        While the owning request is still open, the text is appended to the
        request's response buffer exactly as before. Once the request has
        finished, the text is routed to the session-level background emitter
        so it reaches the client as a ``message`` frame instead of being
        silently lost; the continuation turn's reasoning rides along so the
        client can render it with the answer.

        Args:
            content: Assistant text being delivered.
            model: Model that produced the answer, when known.
            provider: Provider that produced the answer, when known.
        """
        if self._closed:
            if self._background_emit is None:
                logger.debug(
                    "Dropping background tool answer for thread {}: client did not declare background_messages",
                    self._thread_id,
                )
                return
            result = self._background_emit(self._thread_id, content, model, provider, self._continuation_thoughts())
            if inspect.isawaitable(result):
                await result
            return
        result = self._emit(content)
        if inspect.isawaitable(result):
            await result

    async def send_llm_thoughts(self, thoughts: str) -> None:
        """Capture LLM reasoning for the result frame instead of emitting it as text.

        Providers may report reasoning more than once during agentic tool
        loops; the pieces are accumulated in arrival order and joined with
        newlines. Captured text lives only on this request-local object and
        is never written to thread history.

        Args:
            thoughts: The LLM reasoning text to capture.
        """
        if not thoughts:
            return
        if self.response_thoughts is None:
            self.response_thoughts = thoughts
        else:
            self.response_thoughts = f"{self.response_thoughts}\n{thoughts}"

    async def absorb_hidden_turn_reasoning(self) -> None:
        """Re-baseline the continuation snapshot after a hidden turn (task 5).

        A background continuation turn that ended via ``ack_silently()``
        delivered nothing (the bot-level gate suppressed it), so its private
        reasoning was captured after the :meth:`mark_closed` snapshot and
        would otherwise ride the next background continuation's delta as if
        it belonged to that turn. Absorbing it into the baseline keeps the
        hidden turn's CoT off the wire without changing any frame shape.
        """
        self._thoughts_at_close = self.response_thoughts

    async def send_message(self, message: str, reply: bool = True, **kwargs: Any) -> None:
        """Emit assistant text through the request-local callback."""
        result = self._emit(message)
        if inspect.isawaitable(result):
            await result

    async def send_delta(self, text: str) -> None:
        """Forward a live response chunk to the transport's delta buffer.

        The chunk is handed to the session-level ``delta_emit`` callback,
        which appends it to the transport-owned coalescing buffer keyed by
        this request. Chunks arriving after the owning request has finished
        (or from an interface created for a non-streaming client) are
        dropped silently: a late delta must never surface as a ``delta``
        frame after the terminal one, and it must never be routed into the
        background emitter.

        Args:
            text: The partial text chunk to stream.
        """
        if self._closed or self._delta_emit is None or not text:
            return
        result = self._delta_emit(text)
        if inspect.isawaitable(result):
            await result

    @property
    def uploaded_attachments(self) -> list[AttachmentMeta] | None:
        """Validated user uploads carried by the request, if any.

        The stdio runner validates the request's ``attachments`` payload
        before the turn starts and sets this list; the persistence layer
        records the metadata on the turn's user message and the prompt
        builder exposes the storage paths to the agent.
        """
        return self._uploaded_attachments

    @uploaded_attachments.setter
    def uploaded_attachments(self, value: list[AttachmentMeta] | None) -> None:
        """Set the validated user uploads of this request."""
        self._uploaded_attachments = value

    def _attachment_delivery_active(self) -> bool:
        """Report whether attachment frames can be delivered for this request.

        Returns:
            True when the client declared the ``media`` capability and the
            runner supplied the live attachment emitter.
        """
        return self._attachment_emit is not None

    async def _deliver_attachment_payload(self, payload: dict[str, Any], meta: AttachmentMeta) -> None:
        """Emit one attachment frame for the request the client is watching.

        A missing emitter (the client did not declare the ``media``
        capability) is a silent no-op: the metadata stays recorded on the
        interface and lands on the turn's assistant message for later
        recovery through ``get_attachments``.

        Args:
            payload: The attachment frame body.
            meta: The persisted attachment metadata the payload was built
                from.
        """
        if self._attachment_emit is None:
            logger.debug(
                "Dropping attachment frame for thread {}: client did not declare media",
                self._thread_id,
            )
            return
        result = self._attachment_emit(payload)
        if inspect.isawaitable(result):
            await result

    async def _send_images_fallback(self, images: list[BytesIO] | list[str], **kwargs: Any) -> None:
        """Emit image references as text on the JSONL protocol.

        Legacy path for clients that did not declare the ``media``
        capability: the pre-attachment behavior is preserved verbatim.

        Args:
            images: A list of image buffers or image URLs / local paths.
            **kwargs: Additional transport-specific arguments.
        """
        result = self._emit("\n".join(str(image) for image in images))
        if inspect.isawaitable(result):
            await result

    async def create_thread(self, name: str) -> int:
        """Reject creation of threads, which are allocated by the IDE."""
        raise NotImplementedError("IDE threads are allocated by the client")

    async def rename_thread(self, new_name: str) -> bool:
        """Persist the thread name in backend storage and push it to the client.

        IDE threads have no external topic to edit, so the name is registered
        in the user's thread-name map (the same place the clone command uses).
        On success the rename is forwarded to the IDE client as a
        ``thread_renamed`` frame through the thread-name tracker: this is the
        single fire site for every rename path (tool, hidden command), so
        callers never touch the transport. An invalid name is rejected before
        anything is persisted or emitted.

        Args:
            new_name: The new display name for this request's thread.

        Returns:
            True once the name is persisted, False when the name is empty
            after trimming or longer than :data:`MAX_THREAD_NAME_LENGTH`.
        """
        name = new_name.strip()
        if not name or len(name) > MAX_THREAD_NAME_LENGTH:
            return False
        await save_thread_name(storage_id=self.storage_id, thread_id=self.thread_id, name=name)
        thread_name_tracker.thread_renamed(self.thread_id, name)
        return True

    async def delete_thread(self) -> bool:
        """Purge the current IDE thread from backend storage.

        IDE threads have no external topic to delete, so deletion only clears
        the stored messages and every per-thread setting; dropping the client
        side state stays the client's responsibility.

        Returns:
            True once the thread is purged from storage.
        """
        await purge_thread(storage_id=self.storage_id, thread_id=self.thread_id)
        return True
