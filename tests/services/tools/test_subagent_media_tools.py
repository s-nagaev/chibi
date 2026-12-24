"""Subagent media-tool integration: detached interface injection and deliver-or-store."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import application_settings
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.models import AttachmentMeta
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema
from chibi.services.providers.terminal_calls import offered_tools
from chibi.services.providers.tools import media
from chibi.services.providers.tools.common import DelegateTool
from chibi.services.providers.tools.tool import ChibiTool, RegisteredChibiTools
from chibi.services.providers.tools.utils import (
    deliver_or_store_media,
    require_delivering_interface,
    resolve_media_bytes,
)
from chibi.storage.files import get_file_storage
from chibi.storage.files.telegram_storage import TelegramFileStorage


def subagent_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build a sub-agent tool-invocation payload for thread 42 of storage 99."""
    kwargs: dict[str, Any] = {
        "user_id": 1,
        "caller_model": "caller-model",
        "caller_provider": "caller-provider",
        "caller_storage_id": 99,
        "caller_thread_id": 42,
        "interface": SubagentInterface(user_id=1, storage_id=99, thread_id=42),
    }
    kwargs.update(overrides)
    return kwargs


class _StubTool(ChibiTool):
    """Foreground-flagged stub tool used to probe the background gate."""

    register = False
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="stub_tool", description="stub", parameters={"type": "object", "properties": {}}
        ),
    )
    name = "stub_tool"

    @classmethod
    async def function(cls, **kwargs: Any) -> dict[str, Any]:
        return {"detail": "done"}


class TestBackgroundGate:
    """Subagent tool calls can never take the background delivery path."""

    @pytest.mark.asyncio
    async def test_subagent_interface_stays_foreground(self) -> None:
        """run_in_background=True with a detached interface resolves foreground."""
        kwargs = subagent_kwargs(run_in_background=True)
        response = await _StubTool.tool(**kwargs)
        assert response.status == "ok"
        assert response.result == {"detail": "done"}

    @pytest.mark.asyncio
    async def test_delivering_interface_still_backgrounds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A real delivering interface keeps the background branch."""
        interface = Mock()
        interface.delivers_to_user = True
        interface.thread_id = 42
        coro_holder: dict[str, Any] = {}

        def fake_run_task(coro: Any, user_id: int, thread_id: int) -> None:
            coro_holder["coro"] = coro

        monkeypatch.setattr("chibi.services.providers.tools.tool.task_manager.run_task", fake_run_task)
        kwargs = subagent_kwargs(run_in_background=True, interface=interface)
        response = await _StubTool.tool(**kwargs)
        assert response.status == "tool is running in background"
        coro_holder["coro"].close()


class TestCallFunctionsInjection:
    """The detached interface reaches tool payloads, and only there."""

    @pytest.mark.asyncio
    async def test_tool_payload_receives_detached_interface(self) -> None:
        """call_functions injects tool_interface into the tool kwargs."""
        seen: dict[str, Any] = {}

        class ProbeTool(ChibiTool):
            register = True
            run_in_background_by_default = False
            allow_model_to_change_background_mode = False
            definition = ChatCompletionToolParam(
                type="function",
                function=FunctionDefinition(
                    name="probe_tool_for_subagent_injection",
                    description="probe",
                    parameters={"type": "object", "properties": {}},
                ),
            )
            name = "probe_tool_for_subagent_injection"

            @classmethod
            async def function(cls, **kwargs: Any) -> dict[str, Any]:
                seen["interface"] = kwargs.get("interface")
                seen["caller_thread_id"] = kwargs.get("caller_thread_id")
                return {"ok": True}

        from chibi.services.providers.provider import Provider
        from chibi.services.providers.tools.schemas import ToolCallSchema

        detached = SubagentInterface(user_id=1, storage_id=99, thread_id=42)
        call = ToolCallSchema(tool_name="probe_tool_for_subagent_injection", args={})

        RegisteredChibiTools.register(ProbeTool)
        try:
            provider = Provider.__new__(Provider)
            await provider.call_functions(
                calls=[call],
                caller_model="m",
                caller_provider="p",
                caller_storage_id=99,
                caller_thread_id=42,
                user_id=1,
                interface=None,
                tool_interface=detached,
            )
        finally:
            RegisteredChibiTools.deregister_tools([ProbeTool.name])
        assert seen["interface"] is detached
        assert seen["caller_thread_id"] == 42

    def test_d1_offering_unchanged_for_interfaceless_requests(self) -> None:
        """Terminal tools stay unoffered for sub-agent requests (ruling D1)."""
        tools = ["say", "ack_silently", "generate_image"]
        offered = offered_tools(tools, None, name_of=lambda tool: tool)
        assert offered == ["generate_image"]


class TestDeliverOrStore:
    """The uniform media-tool ending."""

    @pytest.mark.asyncio
    async def test_delivering_path_sends(self) -> None:
        """A delivering interface runs the sender and reports sent detail."""
        interface = Mock()
        interface.delivers_to_user = True
        interface.send_audio = AsyncMock()
        result = await deliver_or_store_media(
            interface,
            deliver=interface.send_audio,
            data=b"audio",
            filename="a.mp3",
            mime_type="audio/mpeg",
            kind="audio",
            detail="sent",
        )
        assert result == {"detail": "sent"}
        interface.send_audio.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_detached_path_saves(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A detached interface saves the media and reports delivered: false."""
        monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))
        interface = SubagentInterface(user_id=1, storage_id=99, thread_id=42)
        result = await deliver_or_store_media(
            interface,
            deliver=AsyncMock(),
            data=b"audio-bytes",
            filename="track.mp3",
            mime_type="audio/mpeg",
            kind="audio",
            detail="sent",
        )
        assert result["delivered"] is False
        assert result["path"].startswith(str(tmp_path / "media" / "99" / "42"))
        assert result["filename"] == "track.mp3"
        assert result["mime_type"] == "audio/mpeg"
        assert result["kind"] == "audio"
        assert len(interface.media_attachments) == 1


class TestGenerateImageUniformBranch:
    """generate_image: send for users, save-and-report for subagents."""

    @pytest.fixture()
    def generate_patches(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncMock:
        """Patch the generate_image tool's collaborators; return the generate mock."""
        monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))
        monkeypatch.setattr(media, "user_has_reached_images_generation_limit", AsyncMock(return_value=False))
        generate = AsyncMock(return_value=[])
        monkeypatch.setattr(media, "generate_image", generate)
        return generate

    @pytest.mark.asyncio
    async def test_subagent_context_returns_saved_files(self, generate_patches: AsyncMock) -> None:
        """Images are persisted and their paths returned instead of sent."""
        from io import BytesIO

        generate_patches.return_value = [BytesIO(b"png-bytes")]

        arguments: dict[str, Any] = {
            "provider": "Gemini",
            "image_model": "gemini-image",
            "prompt": "a cat",
            **subagent_kwargs(),
        }
        result = await media.GenerateImageTool.function(**arguments)

        assert result["delivered"] is False
        assert len(result["images"]) == 1
        saved = result["images"][0]
        assert saved["delivered"] is False
        assert isinstance(saved, dict)
        assert "note" in saved
        assert list(saved) == ["path", "filename", "mime_type", "size", "kind", "delivered", "note"]
        assert Path(saved["path"]).exists()
        assert Path(saved["path"]).read_bytes() == b"png-bytes"

    @pytest.mark.asyncio
    async def test_user_context_still_sends(self, generate_patches: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """A delivering interface receives send_images exactly as before."""
        interface = Mock()
        interface.user_id = 1
        interface.delivers_to_user = True
        interface.send_images = AsyncMock()
        generate_patches.return_value = ["https://example.com/image.png"]
        monkeypatch.setattr(media, "download", AsyncMock(return_value=None))

        arguments: dict[str, Any] = {
            "provider": "Gemini",
            "image_model": "gemini-image",
            "prompt": "a cat",
            "user_id": 1,
            "caller_model": "m",
            "caller_provider": "p",
            "caller_storage_id": 99,
            "caller_thread_id": 42,
            "interface": interface,
        }
        result = await media.GenerateImageTool.function(**arguments)

        assert result == {"detail": "Image was successfully generated and sent to user.", "images": []}
        interface.send_images.assert_awaited_once_with(images=["https://example.com/image.png"])

    @pytest.mark.asyncio
    async def test_user_context_reports_delivered_paths(self, generate_patches: AsyncMock) -> None:
        """Metas returned by send_images reach the result as plain delivered dicts."""
        interface = Mock()
        interface.user_id = 1
        interface.delivers_to_user = True
        meta = AttachmentMeta(
            path="/tmp/media/1/42/generated_image_1.png",
            filename="generated_image_1.png",
            mime_type="image/png",
            size=512,
            kind="image",
        )
        interface.send_images = AsyncMock(return_value=[meta])
        generate_patches.return_value = ["https://example.com/image.png"]

        arguments: dict[str, Any] = {
            "provider": "Gemini",
            "image_model": "gemini-image",
            "prompt": "a cat",
            "user_id": 1,
            "caller_model": "m",
            "caller_provider": "p",
            "caller_storage_id": 99,
            "caller_thread_id": 42,
            "interface": interface,
        }
        result = await media.GenerateImageTool.function(**arguments)

        assert result == {
            "detail": "Image was successfully generated and sent to user.",
            "images": [
                {
                    "path": "/tmp/media/1/42/generated_image_1.png",
                    "filename": "generated_image_1.png",
                    "mime_type": "image/png",
                    "size": 512,
                    "kind": "image",
                    "delivered": True,
                }
            ],
        }


class TestParentOnlyGuards:
    """Parent-only tools reject detached interfaces with a clear error."""

    @pytest.mark.asyncio
    async def test_text_to_speech_rejected_for_subagent(self) -> None:
        """text_to_speech refuses to run in a sub-agent context."""
        arguments = {"text": "hello", **subagent_kwargs()}
        with pytest.raises(Exception) as exc_info:
            await media.TextToSpeechTool.function(**arguments)
        assert "parent-only" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_require_delivering_interface_message(self) -> None:
        """The guard explains the deliver-to-parent contract."""
        interface = SubagentInterface(user_id=1, storage_id=99, thread_id=42)
        with pytest.raises(Exception, match="parent-only"):
            require_delivering_interface(interface, tool_name="send_image")


class TestGetFileStorageForSubagent:
    """Identity-bound Telegram file storage for detached interfaces."""

    def test_subagent_interface_gets_resolver_storage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A SubagentInterface builds storage with a lazy bot resolver."""
        monkeypatch.setattr(application_settings, "selected_file_storage", "telegram")
        interface = SubagentInterface(user_id=1, storage_id=99, thread_id=42)
        storage = get_file_storage(interface)
        assert isinstance(storage, TelegramFileStorage)
        assert storage.user_id == 1

    def test_unsupported_interface_still_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Other detached interfaces (e.g. scheduler) stay excluded."""
        from chibi.interfaces.scheduler_interface import StdioSchedulerInterface

        monkeypatch.setattr(application_settings, "selected_file_storage", "telegram")
        interface = StdioSchedulerInterface(user_id=1, storage_id=99, chat_id=7, thread_id=42)
        with pytest.raises(ValueError, match="Unsupported user interface type"):
            get_file_storage(interface)


class TestDelegateAttachments:
    """The delegation result reports media the subagent produced."""

    @pytest.mark.asyncio
    async def test_attachments_travels_to_parent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """media_attachments recorded by the detached interface reach the parent."""
        monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))

        async def fake_subagent_response(**kwargs: Any) -> ChatResponseSchema:
            tool_interface = kwargs["tool_interface"]
            assert isinstance(tool_interface, SubagentInterface)
            await tool_interface.save_media(data=b"png", filename="made.png", kind="image")
            return ChatResponseSchema(answer="done", provider="p", model="m", usage=None)

        async def fake_models_available(user_id: int, **kwargs: Any) -> list[ModelChangeSchema]:
            return [ModelChangeSchema(provider="P", name="m", image_generation=False)]

        kwargs: dict[str, Any] = {
            "prompt": "make media",
            "provider_and_model": "P/m",
            "user_id": 1,
            "caller_model": "caller-model",
            "caller_provider": "caller-provider",
            "caller_storage_id": 99,
            "caller_thread_id": 42,
        }
        with (
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_response),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
        ):
            result = await DelegateTool.function(**kwargs)

        assert result["response"] == "done"
        assert len(result["attachments"]) == 1
        attachment = result["attachments"][0]
        assert attachment["kind"] == "image"
        assert attachment["filename"] == "made.png"
        assert Path(attachment["payload"]).exists()


class TestResolveMediaBytes:
    """Generated media source resolution."""

    @pytest.mark.asyncio
    async def test_bytes_pass_through(self) -> None:
        """Raw bytes are returned unchanged."""
        assert await resolve_media_bytes(b"data") == b"data"

    @pytest.mark.asyncio
    async def test_bytesio_unwrapped(self) -> None:
        """BytesIO buffers are read out."""
        from io import BytesIO

        assert await resolve_media_bytes(BytesIO(b"buf")) == b"buf"

    @pytest.mark.asyncio
    async def test_missing_path_raises(self) -> None:
        """A non-existent path is a tool error, not a crash."""
        from chibi.services.providers.tools.exceptions import ToolException

        with pytest.raises(ToolException):
            await resolve_media_bytes("/nonexistent/file.png")


class TestSubagentResponseWiring:
    """get_sub_agent_response forwards the detached interface to the provider."""

    @pytest.mark.asyncio
    async def test_tool_interface_reaches_provider_call(self) -> None:
        """The detached interface travels into provider.get_chat_response."""
        from unittest.mock import MagicMock

        from chibi.schemas.app import ChatResponseSchema
        from chibi.services.providers.tools import utils as tools_utils

        recorded: dict[str, Any] = {}

        async def fake_get_chat_response(**kwargs: Any) -> Any:
            recorded.update(kwargs)
            return ChatResponseSchema(answer="done", provider="p", model="m", usage=None), []

        async def fake_run_with_failover(**kwargs: Any) -> Any:
            response, _ = await kwargs["call"](kwargs["primary_provider"], kwargs["model"])
            return SimpleNamespace(response=response)

        user = MagicMock()
        provider = MagicMock()
        provider.get_chat_response = fake_get_chat_response
        user.providers.get.return_value = provider
        user.get_effective_working_dir.return_value = "/tmp"
        db = MagicMock()
        db.get_or_create_user = AsyncMock(return_value=user)

        detached = SubagentInterface(user_id=1, storage_id=99, thread_id=42)

        with patch.object(tools_utils, "run_with_failover", side_effect=fake_run_with_failover):
            inner = cast(Callable[..., Any], tools_utils.get_sub_agent_response.__wrapped__)
            await inner(
                db,
                user_id=1,
                prompt="do things",
                model_name="m",
                provider_name="p",
                caller_storage_id=99,
                caller_thread_id=42,
                tool_interface=detached,
            )

        assert recorded["tool_interface"] is detached
