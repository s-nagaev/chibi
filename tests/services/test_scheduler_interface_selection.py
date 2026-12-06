"""Runner-aware scheduler interface selection and stdio failure delivery."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import chibi.services.jobs.agent_task as agent_task_module
from chibi.constants import IDE_STORAGE_ID
from chibi.interfaces.scheduler_interface import (
    SchedulerInterface,
    StdioSchedulerInterface,
    clear_stdio_delivery_emitter,
    get_stdio_attachment_emitter,
    get_stdio_delivery_emitter,
    set_stdio_delivery_emitter,
)
from chibi.schemas.scheduler import AgentJobPayload
from chibi.services.jobs.agent_task import _build_interface, _notify_failure
from chibi.storage import attachments as attachment_storage

pytestmark = pytest.mark.asyncio


def monkeypatch_local_data(tmp_path: Any) -> None:
    """Redirect the attachment storage root into a temporary directory.

    Args:
        tmp_path: Pytest temporary directory to use as the data root.
    """
    attachment_storage.application_settings.local_data_path = str(tmp_path)


STDIO_PAYLOAD_KWARGS = {
    "user_id": IDE_STORAGE_ID,
    "storage_id": IDE_STORAGE_ID,
    "chat_id": IDE_STORAGE_ID,
    "thread_id": 42,
    "title": "Stdio heartbeat",
    "action": {"type": "notify", "message": "Stdio heartbeat"},
}


@pytest.fixture(autouse=True)
def _clean_emitter():
    """Ensure the module-level emitter registry is clean around every test."""
    clear_stdio_delivery_emitter()
    yield
    clear_stdio_delivery_emitter()


@pytest.fixture(autouse=True)
def _reset_anti_flood_state():
    """Reset the in-memory anti-flood state around every test."""
    agent_task_module._failure_notify_timestamps.clear()
    yield
    agent_task_module._failure_notify_timestamps.clear()


class TestBuildInterfaceSelection:
    """_build_interface switches on application_settings.client."""

    async def test_telegram_client_gets_telegram_interface(self) -> None:
        """The Telegram process keeps delivering through SchedulerInterface."""
        settings = SimpleNamespace(client="telegram")
        with patch("chibi.services.jobs.agent_task.application_settings", settings):
            interface = _build_interface(
                AgentJobPayload.model_validate(
                    {
                        "job_id": "agent:1:job",
                        **{
                            "user_id": 1,
                            "storage_id": 1,
                            "chat_id": 555,
                            "thread_id": 42,
                            "title": "T",
                            "action": {"type": "notify", "message": "x"},
                        },
                    }
                )
            )

        assert isinstance(interface, SchedulerInterface)
        assert interface.user_id == 1
        assert interface.storage_id == 1
        assert interface.chat_id == 555
        assert interface.thread_id == 42

    @pytest.mark.parametrize("client", ["tui", "vscode", "pycharm", "neovim"])
    async def test_stdio_clients_get_stdio_interface(self, client: str) -> None:
        """Every non-telegram client (stdio/IDE) gets StdioSchedulerInterface."""
        settings = SimpleNamespace(client=client)
        with patch("chibi.services.jobs.agent_task.application_settings", settings):
            interface = _build_interface(
                AgentJobPayload.model_validate({"job_id": "agent:-10000000000000000:job", **STDIO_PAYLOAD_KWARGS})
            )

        assert isinstance(interface, StdioSchedulerInterface)
        assert interface.user_id == IDE_STORAGE_ID
        assert interface.storage_id == IDE_STORAGE_ID
        assert interface.thread_id == 42


class TestStdioSchedulerInterface:
    """Delivery behavior of the stdio scheduler interface."""

    async def test_send_message_uses_registered_emitter(self) -> None:
        """send_message hands (thread_id, content, thoughts) to the session emitter."""
        delivered: list[tuple[int, str, str | None]] = []

        async def emitter(thread_id: int, content: str, thoughts: str | None) -> None:
            delivered.append((thread_id, content, thoughts))

        set_stdio_delivery_emitter(emitter)
        interface = StdioSchedulerInterface(
            user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
        )

        await interface.send_message(message="Job answer")

        assert delivered == [(42, "Job answer", None)]

    async def test_send_message_without_session_drops_quietly(self) -> None:
        """With no stdio session connected the message is dropped, not raised."""
        interface = StdioSchedulerInterface(
            user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
        )

        await interface.send_message(message="Nobody is listening")

        assert get_stdio_delivery_emitter() is None

    async def test_media_delivery_without_session_records_metadata(self, tmp_path: Any) -> None:
        """Media delivery no longer raises: it records metadata for recovery.

        Without a connected stdio session (or without the client-declared
        ``media`` capability) the frames are dropped, but the attachment
        metadata is recorded on the interface so the turn's message carries
        it for the ``get_attachments`` history command.
        """
        monkeypatch_local_data(tmp_path)
        interface = StdioSchedulerInterface(
            user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
        )

        await interface.send_document(document=b"doc", filename="doc.txt")
        await interface.send_audio(audio=b"audio", title="sound")
        await interface.send_video(video=b"video", title="clip")

        assert get_stdio_attachment_emitter() is None
        assert len(interface.media_attachments) == 3
        assert {meta.kind for meta in interface.media_attachments} == {"file", "audio", "video"}
        for meta in interface.media_attachments:
            assert Path(meta.path).is_file()


class TestStdioNotifyFailure:
    """_notify_failure works in stdio without any Telegram configuration."""

    async def test_failure_notification_reaches_session_emitter(self) -> None:
        """The failure note is delivered as a message frame, no ConfigurationError."""
        delivered: list[tuple[int, str, str | None]] = []

        async def emitter(thread_id: int, content: str, thoughts: str | None) -> None:
            delivered.append((thread_id, content, thoughts))

        set_stdio_delivery_emitter(emitter)
        with (
            patch(
                "chibi.services.jobs.agent_task.application_settings",
                SimpleNamespace(client="vscode", scheduler_failure_notify=True),
            ),
            patch(
                "chibi.interfaces.scheduler_interface._get_scheduler_bot",
                side_effect=AssertionError("Telegram bot must not be touched in stdio delivery"),
            ),
        ):
            payload = AgentJobPayload.model_validate(
                {"job_id": "agent:-10000000000000000:broken", **STDIO_PAYLOAD_KWARGS}
            )
            await _notify_failure(payload, reason="RuntimeError: boom")

        assert len(delivered) == 1
        thread_id, message, _thoughts = delivered[0]
        assert thread_id == 42
        assert "agent:-10000000000000000:broken" in message
        assert "RuntimeError: boom" in message

    async def test_failure_notification_without_session_drops_quietly(self) -> None:
        """A failed job in a stdio process without a connected session never raises."""
        with patch(
            "chibi.services.jobs.agent_task.application_settings",
            SimpleNamespace(client="vscode", scheduler_failure_notify=True),
        ):
            payload = AgentJobPayload.model_validate(
                {"job_id": "agent:-10000000000000000:broken", **STDIO_PAYLOAD_KWARGS}
            )
            await _notify_failure(payload, reason="RuntimeError: boom")


class TestUploadedFileStorageFlag:
    """Scheduler interfaces must opt out of uploaded-file storage lookups."""

    async def test_scheduler_interface_disables_uploaded_file_storage(self) -> None:
        """Self-wake turns have no update context, so get_file_storage must not be consulted."""
        interface = SchedulerInterface(user_id=1, storage_id=1, chat_id=1)
        assert interface.uses_uploaded_file_storage is False

    async def test_stdio_scheduler_interface_disables_uploaded_file_storage(self) -> None:
        """The stdio counterpart likewise declares no uploaded-files storage."""
        interface = StdioSchedulerInterface(user_id=1, storage_id=1, chat_id=1)
        assert interface.uses_uploaded_file_storage is False
