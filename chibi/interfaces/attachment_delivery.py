"""Shared attachment delivery for the stdio desktop transports.

Both desktop delivery surfaces (:class:`chibi.interfaces.stdio_interface.StdioInterface`
for interactive turns and
:class:`chibi.interfaces.scheduler_interface.StdioSchedulerInterface` for
scheduled and background turns) persist every produced media item into the
backend media storage and hand its metadata to the transport as an
``attachment`` frame. The bytes themselves never travel on the JSONL wire;
the client reads the files from the shared media directory.
"""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any

from loguru import logger

from chibi.models import AttachmentKind, AttachmentMeta
from chibi.storage import attachments as attachment_storage

_URL_SCHEMES = ("http://", "https://")


def _is_url_payload(meta: AttachmentMeta) -> bool:
    """Report whether the metadata points at a remote URL instead of a stored file.

    Args:
        meta: Attachment metadata to classify.

    Returns:
        True when the payload is a URL that was never written to the media
        storage; False when it points at a persisted file.
    """
    return meta.path.startswith(_URL_SCHEMES)


def attachment_frame_payload(meta: AttachmentMeta, caption: str | None = None) -> dict[str, Any]:
    """Build the wire payload of one attachment frame from its metadata.

    Args:
        meta: Attachment metadata persisted (or persisted-like) on the backend.
        caption: Optional display caption supplied with the media.

    Returns:
        The ``attachment``-frame body: kind, mime type, filename, size,
        source, payload and caption.
    """
    return {
        "kind": meta.kind,
        "mime_type": meta.mime_type,
        "filename": meta.filename,
        "size": meta.size,
        "source": "url" if _is_url_payload(meta) else "file",
        "payload": meta.path,
        "caption": caption,
    }


class AttachmentDeliveryMixin:
    """Media ``send_*`` implementations that deliver through the attachment path.

    Every produced media item is saved into the backend media storage and
    recorded on the interface's :attr:`media_attachments` list; the turn
    persistence layer stamps that list onto the assistant message of the
    turn. The frame emission itself is delegated to
    :meth:`_deliver_attachment_payload`, implemented per transport. When the
    transport cannot deliver frames (the client did not declare the ``media``
    capability) the metadata is still recorded, so a later
    ``get_attachments`` call can recover the media from history.
    """

    @property
    def storage_id(self) -> int:
        """Storage identity owning the media directory; provided by the transport."""
        raise NotImplementedError

    @property
    def thread_id(self) -> int:
        """Thread the produced media belongs to; provided by the transport."""
        raise NotImplementedError

    @property
    def media_attachments(self) -> list[AttachmentMeta]:
        """Attachments produced on this interface during the current turn."""
        attachments = getattr(self, "_media_attachments", None)
        if attachments is None:
            attachments = []
            self._media_attachments = attachments
        return attachments

    def _attachment_delivery_active(self) -> bool:
        """Report whether this transport can emit attachment frames."""
        raise NotImplementedError

    async def _deliver_attachment_payload(self, payload: dict[str, Any], meta: AttachmentMeta) -> None:
        """Deliver one attachment frame payload; implemented per transport."""
        raise NotImplementedError

    async def _attachment_meta(
        self,
        source: bytes | BytesIO | str,
        filename: str | None,
        mime_type: str | None,
        kind: AttachmentKind,
    ) -> AttachmentMeta:
        """Resolve one media source into persisted attachment metadata.

        Binary inputs are written straight into the media storage. String
        inputs are either http(s) URLs (downloaded best effort; on a download
        failure the URL itself becomes the attachment payload with
        ``source`` ``url``) or local paths (read and re-saved under the
        media storage).

        Args:
            source: Raw bytes, a ``BytesIO`` buffer, an http(s) URL or a
                local file path.
            filename: Display filename hint.
            mime_type: Known MIME type hint.
            kind: Presentation kind of the media.

        Returns:
            The persisted attachment metadata.

        Raises:
            TypeError: If the source type is not supported.
            AttachmentValidationError: If the media exceeds its size cap.
        """
        storage_id = str(self.storage_id)
        thread_id = self.thread_id
        if isinstance(source, bytes):
            return await asyncio.to_thread(
                attachment_storage.save_media_file,
                source,
                storage_id,
                thread_id,
                filename,
                mime_type,
                kind,
            )
        if isinstance(source, BytesIO):
            return await asyncio.to_thread(
                attachment_storage.save_media_file,
                source.getvalue(),
                storage_id,
                thread_id,
                filename or getattr(source, "name", None),
                mime_type,
                kind,
            )
        if isinstance(source, str):
            if source.startswith(_URL_SCHEMES):
                return await self._attachment_meta_from_url(
                    url=source, filename=filename, mime_type=mime_type, kind=kind
                )
            path = Path(source).expanduser()
            data = await asyncio.to_thread(path.read_bytes)
            return await asyncio.to_thread(
                attachment_storage.save_media_file,
                data,
                storage_id,
                thread_id,
                filename or path.name,
                mime_type,
                kind,
            )
        raise TypeError(f"Unsupported media source type: {type(source).__name__}")

    async def _attachment_meta_from_url(
        self, url: str, filename: str | None, mime_type: str | None, kind: AttachmentKind
    ) -> AttachmentMeta:
        """Download a remote URL into the media storage, degrading to the URL.

        A failed download must never fail the tool call: the URL itself is
        delivered as the attachment payload (``source`` ``url``) so the
        client can still fetch it through the backend download command.

        Args:
            url: The remote media URL.
            filename: Display filename hint.
            mime_type: Known MIME type hint.
            kind: Presentation kind of the media.

        Returns:
            The persisted attachment metadata (file payload on a successful
            download, URL payload otherwise).
        """
        from chibi.services.providers.tools.utils import download

        data = await download(url)
        base_name = url.rstrip("/").rsplit("/", 1)[-1] or url
        if data is None:
            logger.warning("Delivering {} as a URL attachment: the download failed", url)
            return AttachmentMeta(
                path=url,
                filename=attachment_storage.sanitize_filename(filename or base_name),
                mime_type=attachment_storage.normalize_mime_type(mime_type)
                if mime_type
                else attachment_storage.guess_mime_type(base_name),
                size=0,
                kind=kind,
            )
        return await asyncio.to_thread(
            attachment_storage.save_media_file,
            data,
            str(self.storage_id),
            self.thread_id,
            filename or base_name,
            mime_type,
            kind,
        )

    async def _deliver_media(
        self,
        source: bytes | BytesIO | str,
        filename: str | None,
        mime_type: str | None,
        kind: AttachmentKind,
        caption: str | None,
    ) -> AttachmentMeta | None:
        """Persist one media item and emit its attachment frame.

        The metadata is recorded on :attr:`media_attachments` even when the
        transport cannot deliver a frame right now, so history recovery via
        ``get_attachments`` still sees the media. A URL that could not be
        downloaded is delivered by URL alone, so nothing is saved on disk.

        Args:
            source: Raw bytes, a ``BytesIO`` buffer, an http(s) URL or a
                local file path.
            filename: Display filename hint.
            mime_type: Known MIME type hint.
            kind: Presentation kind of the media.
            caption: Optional display caption.

        Returns:
            The attachment metadata of the file that was saved, or None when
            the item persisted nothing (a URL payload whose download failed).
        """
        meta = await self._attachment_meta(source, filename=filename, mime_type=mime_type, kind=kind)
        self.media_attachments.append(meta)
        await self._deliver_attachment_payload(attachment_frame_payload(meta, caption), meta)
        if _is_url_payload(meta):
            return None
        return meta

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
        """Deliver audio through the attachment path.

        Args:
            audio: The audio bytes, an http(s) URL or a local file path.
            reply: Whether to reply to the user's message; ignored on the
                attachment path.
            title: The title of the audio; used as the display filename when
                no explicit filename is supplied.
            caption: The caption for the audio.
            performer: The performer of the audio; metadata only.
            duration: The duration of the audio in seconds; metadata only.
            thumbnail: The thumbnail data; not carried by attachment frames.
            filename: The display filename for the audio.
            **kwargs: Additional transport-specific arguments.
        """
        await self._deliver_media(audio, filename=filename or title, mime_type=None, kind="audio", caption=caption)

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
        """Deliver video through the attachment path.

        Args:
            video: The video bytes, an http(s) URL or a local file path.
            reply: Whether to reply to the user's message; ignored on the
                attachment path.
            title: The title of the video; used as the display filename when
                no explicit filename is supplied.
            caption: The caption for the video.
            duration: The duration of the video in seconds; metadata only.
            thumbnail: The thumbnail data; not carried by attachment frames.
            filename: The display filename for the video.
            **kwargs: Additional transport-specific arguments.
        """
        await self._deliver_media(video, filename=filename or title, mime_type=None, kind="video", caption=caption)

    async def send_images(
        self, images: list[BytesIO] | list[str], reply: bool = True, **kwargs: Any
    ) -> list[AttachmentMeta]:
        """Deliver images through the attachment path.

        When the transport cannot emit attachment frames the images fall
        back to :meth:`_send_images_fallback`, which keeps the pre-attachment
        behavior of each transport and persists nothing.

        Args:
            images: A list of image buffers or image URLs / local paths.
            reply: Whether to reply to the user's message; ignored on the
                attachment path.
            **kwargs: Additional transport-specific arguments.

        Returns:
            The metadata of every image that was persisted, in the order the
            images were delivered; an empty list when nothing was saved.
        """
        if not self._attachment_delivery_active():
            await self._send_images_fallback(images, **kwargs)
            return []
        caption = kwargs.get("caption")
        metas: list[AttachmentMeta] = []
        for image in images:
            meta = await self._deliver_media(image, filename=None, mime_type=None, kind="image", caption=caption)
            if meta is not None:
                metas.append(meta)
        return metas

    async def send_document(
        self,
        document: bytes | BytesIO,
        filename: str | None = None,
        caption: str | None = None,
        thumbnail: bytes | None = None,
        **kwargs: Any,
    ) -> None:
        """Deliver a document file through the attachment path.

        Args:
            document: The document bytes or a ``BytesIO`` buffer.
            filename: The display filename for the document.
            caption: The caption for the document.
            thumbnail: The thumbnail data; not carried by attachment frames.
            **kwargs: Additional transport-specific arguments.
        """
        await self._deliver_media(document, filename=filename, mime_type=None, kind="file", caption=caption)

    async def _send_images_fallback(self, images: list[BytesIO] | list[str], **kwargs: Any) -> None:
        """Handle images when attachment frames cannot be delivered."""
        logger.debug("Dropping {} image(s): attachment delivery is not active on this transport", len(images))
