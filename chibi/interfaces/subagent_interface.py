"""Detached identity-only interface for delegated sub-agent requests.

The parent's live interface object is deliberately never propagated into a
sub-agent request (reentrancy), and :class:`SubagentInterface` is the safe
replacement: it carries only the parent session's identity so tools can
resolve quotas, thread-scoped settings and media storage, while every
user-facing delivery method is structurally closed. It is injected into the
tool layer only (``tool_context["interface"]``); the LLM-loop seams keep
seeing ``interface=None``, so tool offering (terminal tools), turn-end
validation and streaming semantics are unchanged.
"""

import asyncio
from io import BytesIO
from typing import Any

from loguru import logger
from telegram import Bot

from chibi.interfaces.interface import UserInterface
from chibi.models import AttachmentKind, AttachmentMeta
from chibi.storage import attachments as attachment_storage

_NOT_DELIVERABLE = (
    "Subagents cannot deliver content to the user directly. Return the result "
    "text (or the saved file path) to the parent model in your report instead."
)


class SubagentInterface(UserInterface):
    """Identity-only interface with every delivery channel closed.

    Built from the parent session's ``(user_id, storage_id, thread_id)`` by the
    delegate tool. ``delivers_to_user`` is ``False``, so media tools route
    their results through :meth:`save_media` instead of sending, and every
    ``send_*`` method raises: even a buggy tool call cannot reach the user.
    """

    delivers_to_user: bool = False
    uses_uploaded_file_storage: bool = False

    def __init__(self, user_id: int, storage_id: int, thread_id: int = 0, subagent_id: str | None = None) -> None:
        """Initialize the interface from the parent session identity.

        Args:
            user_id: User identifier of the delegating account.
            storage_id: Parent session storage key; also used as the media
                storage owner so produced files land where the parent (and
                desktop clients via ``get_attachments``) can reach them.
            thread_id: Parent session thread the media belongs to.
            subagent_id: Identifier of the delegated subagent instance. The
                provider layer copies it onto every tool payload the subagent
                issues, so tool_event frames emitted inside the subagent can
                be attributed to it.
        """
        self._user_id = user_id
        self._storage_id = storage_id
        self._thread_id = thread_id
        self.subagent_id = subagent_id

    @property
    def chat_id(self) -> str | int:
        """Returns the chat identifier.

        There is no live chat in a sub-agent request; the storage key is
        returned so chat-scoped tool fallbacks (e.g. ``schedule_task``)
        behave exactly as they do for other interface-less requests.

        Returns:
            The storage identifier.
        """
        return self._storage_id

    @property
    def user_id(self) -> int:
        """Returns the user identifier.

        Returns:
            The user identifier.
        """
        return self._user_id

    @property
    def storage_id(self) -> int:
        """Returns the parent session storage key.

        Returns:
            The storage identifier.
        """
        return self._storage_id

    @property
    def thread_id(self) -> int:
        """Returns the parent session thread identifier.

        Returns:
            The thread identifier.
        """
        return self._thread_id

    @property
    def user_data(self) -> str:
        """Returns a string representation of the sub-agent owner.

        Returns:
            The user data string.
        """
        return f"User #{self._user_id} (subagent)"

    @property
    def chat_data(self) -> str:
        """Returns a string representation of the parent session context.

        Returns:
            The chat data string.
        """
        return f"storage #{self._storage_id}, thread #{self._thread_id}"

    @property
    def media_attachments(self) -> list[AttachmentMeta]:
        """Attachments produced on this interface during the delegation.

        Returns:
            The list of persisted attachment metadata.
        """
        attachments = getattr(self, "_media_attachments", None)
        if attachments is None:
            attachments = []
            self._media_attachments = attachments
        return attachments

    @property
    def attached_document(self) -> dict[str, str] | None:
        """Returns the attached document data if present, otherwise None.

        Returns:
            None (a sub-agent request has no incoming message).
        """
        return None

    @property
    def attached_document_caption(self) -> str | None:
        """Returns the caption of the attached document if present.

        Returns:
            None (a sub-agent request has no incoming message).
        """
        return None

    async def save_media(
        self,
        data: bytes,
        filename: str | None = None,
        mime_type: str | None = None,
        kind: AttachmentKind = "image",
    ) -> AttachmentMeta:
        """Persist media bytes into the backend attachment storage.

        The file is written under the parent session's media directory
        (``media/<storage_id>/<thread_id>/``) and its metadata is recorded on
        :attr:`media_attachments`, which the delegate tool reports back to the
        parent model.

        Args:
            data: Raw media bytes to persist.
            filename: Display filename hint; sanitized and kept as metadata only.
            mime_type: Known MIME type; guessed from the filename when omitted.
            kind: Presentation kind of the media.

        Returns:
            Metadata pointing at the written file inside the media storage.
        """
        meta = await asyncio.to_thread(
            attachment_storage.save_media_file,
            data=data,
            storage_id=str(self._storage_id),
            thread_id=self._thread_id,
            filename=filename,
            mime_type=mime_type,
            kind=kind,
        )
        self.media_attachments.append(meta)
        logger.bind(user_id=self._user_id).log(
            "TOOL",
            f"SubagentInterface: saved media {meta.filename} ({meta.kind}, {meta.size} bytes) "
            f"for the parent to deliver.",
        )
        return meta

    async def resolve_bot(self) -> Bot:
        """Return the shared Telegram Bot for identity-bound file reads.

        Reuses the scheduler bot instance: Telegram file tools
        (``read_telegram_file``, ``get_file_info``, ``analyze_image`` and
        ``ocr_pdf`` by ``file_id``) only need download access to the user's
        stored documents, which is read-only.

        Returns:
            The shared Telegram Bot instance.

        Raises:
            ConfigurationError: If no Telegram bot token is configured.
        """
        from chibi.interfaces.scheduler_interface import _get_scheduler_bot  # Circular import avoidance

        return await _get_scheduler_bot()

    async def get_text_prompt(self) -> str | None:
        """Retrieves the text prompt from the current message.

        Returns:
            None (a sub-agent request has no incoming user message).
        """
        return None

    async def get_voice_prompt(self) -> BytesIO | None:
        """Retrieves the voice prompt as a BytesIO object if present.

        Returns:
            None (voice input is not supported in sub-agent requests).
        """
        return None

    async def get_caption(self) -> str | None:
        """Retrieve the caption attached to the current message.

        Returns:
            None (a sub-agent request has no incoming message).
        """
        return None

    def set_caption(self, caption: str) -> None:
        """Store a caption for use during subsequent media sends.

        No-op: there is no incoming message to take a caption from.

        Args:
            caption: The caption text to associate with the next media message.
        """
        return None

    async def send_action_typing(self) -> None:
        """Sends a typing action to the user. No-op in sub-agent context."""
        return None

    async def send_action_uploading_photo(self) -> None:
        """Sends an uploading photo action to the user. No-op in sub-agent context."""
        return None

    async def send_action_recording(self) -> None:
        """Sends a recording voice action to the user. No-op in sub-agent context."""
        return None

    async def send_reaction(self, reaction: str) -> None:
        """Sends a reaction to the user's message. No-op in sub-agent context.

        Args:
            reaction: The reaction to send.
        """
        logger.debug(f"SubagentInterface: reaction '{reaction}' skipped — no user message to react to.")
        return None

    async def delete_last_user_message(self) -> None:
        """Deletes the last message sent by the user. No-op in sub-agent context."""
        return None

    async def send_message(self, message: str, reply: bool = True, **kwargs: Any) -> None:
        """Sends a text message to the user. Always raises in sub-agent context.

        Args:
            message: The text content to send.
            reply: Whether to reply to the user's message.
            **kwargs: Additional arguments for the message sending function.

        Raises:
            NotImplementedError: Subagents cannot deliver to the user.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def send_audio(
        self,
        audio: bytes | str,
        reply: bool = True,
        title: str | None = None,
        caption: str | None = None,
        performer: str | None = None,
        duration: int | None = None,
        thumbnail: bytes | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Sends an audio file to the user. Always raises in sub-agent context.

        Args:
            audio: The audio data or path to send.
            reply: Whether to reply to the user's message.
            title: The title of the audio.
            caption: The caption for the audio.
            performer: The performer of the audio.
            duration: The duration of the audio in seconds.
            thumbnail: The thumbnail data for the audio.
            filename: The filename for the audio.
            **kwargs: Additional arguments for the audio sending function.

        Raises:
            NotImplementedError: Subagents cannot deliver to the user.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def send_video(
        self,
        video: bytes | str,
        reply: bool = True,
        title: str | None = None,
        caption: str | None = None,
        duration: int | None = None,
        thumbnail: bytes | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Sends a video file to the user. Always raises in sub-agent context.

        Args:
            video: The video data or path to send.
            reply: Whether to reply to the user's message.
            title: The title of the video.
            caption: The caption for the video.
            duration: The duration of the video in seconds.
            thumbnail: The thumbnail data for the video.
            filename: The filename for the video.
            **kwargs: Additional arguments for the video sending function.

        Raises:
            NotImplementedError: Subagents cannot deliver to the user.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def send_images(
        self, images: list[BytesIO] | list[str], reply: bool = True, **kwargs: Any
    ) -> list[AttachmentMeta]:
        """Sends a list of images to the user. Always raises in sub-agent context.

        Args:
            images: A list of image data or paths to send.
            reply: Whether to reply to the user's message.
            **kwargs: Additional arguments for the image sending function.

        Returns:
            Never returns: the call raises before any delivery.

        Raises:
            NotImplementedError: Subagents cannot deliver to the user.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def send_document(
        self,
        document: bytes | BytesIO,
        filename: str | None = None,
        caption: str | None = None,
        thumbnail: bytes | None = None,
        **kwargs: Any,
    ) -> None:
        """Sends a document file to the user. Always raises in sub-agent context.

        Args:
            document: The document data to send.
            filename: The filename for the document.
            caption: The caption for the document.
            thumbnail: The thumbnail data for the document.
            **kwargs: Additional arguments for the document sending function.

        Raises:
            NotImplementedError: Subagents cannot deliver to the user.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def create_thread(self, name: str) -> int:
        """Create a new thread/topic. Always raises in sub-agent context.

        Args:
            name: The name of the thread to create.

        Raises:
            NotImplementedError: Subagents cannot manage user threads.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def rename_thread(self, new_name: str) -> bool:
        """Rename the current thread/topic. Always raises in sub-agent context.

        Args:
            new_name: The new name of the thread.

        Raises:
            NotImplementedError: Subagents cannot manage user threads.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)

    async def delete_thread(self) -> bool:
        """Delete the current thread/topic. Always raises in sub-agent context.

        Raises:
            NotImplementedError: Subagents cannot manage user threads.
        """
        raise NotImplementedError(_NOT_DELIVERABLE)
