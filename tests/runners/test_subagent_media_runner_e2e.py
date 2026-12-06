"""Runner-level end-to-end coverage for subagent media tools.

The tool/provider layer has its own suite
(``tests/services/tools/test_subagent_media_tools.py``); this module closes the
independent-review gap (``subagent_media_tools_runner_review.md``, Q6): no
runner-level end-to-end test for either parent-runner combination.

The REAL provider tool loop is driven for both parents over the same scenario:
parent loop calls ``delegate_task`` -> subagent loop calls ``generate_image``
(image provider mocked) -> ``SubagentInterface.save_media`` stores the file
under ``media/<storage_id>/<thread_id>/`` -> ``delegate_task`` reports the
attachments payload back to the parent -> the parent delivers the stored file
to the user through its own channel (``send_image`` -> Telegram bot, mocked /
``send_image`` -> stdio attachment frame). All LLM responses are scripted at
the OpenAI-compatible client seam; no network, no real bot.

Runner-independence is pinned by comparing both runs: the same storage path
pattern, the same attachments payload shape and exactly one user-facing media
send, issued by the parent only.
"""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, PropertyMock, patch

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionMessageToolCall
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import Function
from telegram.constants import ChatType

import chibi.services.providers.tools  # noqa: F401  (side effect: primes chibi.config)
from chibi.config import application_settings, gpt_settings
from chibi.constants import IDE_STORAGE_ID
from chibi.interfaces.stdio_interface import StdioInterface
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.interfaces.telegram_interface import TelegramInterface
from chibi.models import Message
from chibi.services.providers.moonshotai import MoonshotAI
from chibi.services.providers.tools import media
from chibi.services.providers.tools.common import DelegateTool
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.send import SendImageTool
from chibi.storage.database import _db_provider

TEST_TOKEN = "test-token-runner-e2e"
TEST_MODEL = "kimi-k2.6"
TELEGRAM_STORAGE_ID = 77
THREAD_ID = 42
DELEGATE_PROMPT = "Generate an image of a cat and hand it back to me as an attachment."
SUBAGENT_REPORT = "Report: generated the image and saved it for the parent model to deliver."
PARENT_ANSWER = "Here is the image you asked for."
PNG_BYTES = b"png-bytes"


@dataclass
class ScenarioResult:
    """Everything a runner-level scenario run observed."""

    answer: str
    delegate_result: dict[str, Any]
    attachments: list[dict[str, Any]]
    subagent_interface: SubagentInterface
    media_files: list[Path]


# ---------------------------------------------------------------------------
# Scripted LLM seam (OpenAI-compatible chat completions client)
# ---------------------------------------------------------------------------


def _tool_call(name: str, arguments: dict[str, Any], call_id: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=json.dumps(arguments))
    )


def _completion_with_tool_calls(tool_calls: list[ChatCompletionMessageToolCall]) -> ChatCompletion:
    choice = Choice(
        index=0,
        message=ChatCompletionMessage(role="assistant", content="", tool_calls=tool_calls),
        finish_reason="tool_calls",
    )
    return ChatCompletion(id="e2e-id", choices=[choice], created=1234567890, model=TEST_MODEL, object="chat.completion")


def _completion_with_text(text: str) -> ChatCompletion:
    choice = Choice(
        index=0,
        message=ChatCompletionMessage(role="assistant", content=text, tool_calls=None),
        finish_reason="stop",
    )
    return ChatCompletion(id="e2e-id", choices=[choice], created=1234567890, model=TEST_MODEL, object="chat.completion")


def _cc_client(create_mock: AsyncMock) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))


def _delegate_attachments_from_wire(
    messages: list[ChatCompletionMessageParam],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract the delegate_task tool result and its attachments from the wire."""
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        data = json.loads(str(message["content"]))
        if data.get("tool_name") == "delegate_task" and isinstance(data.get("result"), dict):
            attachments = data["result"].get("attachments")
            if attachments:
                return data["result"], attachments
    raise AssertionError("delegate_task tool result with attachments was not found on the wire")


def _stub_user(provider: Any) -> Mock:
    """A user double wiring one real provider instance into every registry seam."""
    user = Mock()
    user.id = 1
    user.providers = Mock()
    user.providers.get = Mock(return_value=provider)
    user.providers.chat_ready = {}
    user.providers.available_instances = []
    user.stt_provider = None
    user.tts_provider = None
    user.get_effective_working_dir = Mock(return_value="/tmp/runner-e2e")
    user.get_active_llm_provider = Mock(return_value=provider)
    user.get_active_llm_model = Mock(return_value=TEST_MODEL)
    user.get_available_models = AsyncMock(return_value=[])
    user.llm_skills = []
    user.info = "test user"
    user.thread_notes = {}
    user.thread_usage = {}
    return user


def _stub_db(user: Any) -> AsyncMock:
    db = AsyncMock()
    db.get_or_create_user = AsyncMock(return_value=user)
    db.get_conversation_messages = AsyncMock(return_value=[])
    return db


def _prompt_patches(user: Any) -> tuple[Any, ...]:
    """Real ``prepare_system_prompt`` with only its environment edges patched."""
    return (
        patch("chibi.services.providers.utils.get_chibi_user", new=AsyncMock(return_value=user)),
        patch("chibi.services.providers.utils.get_available_skills", return_value=[]),
        patch(
            "chibi.services.providers.tools.scheduler.application_settings",
            SimpleNamespace(scheduler_tool_enabled=True, client="telegram"),
        ),
    )


def _no_retry_patch() -> Any:
    """Bypass the tenacity decorator on the shared CC ``get_chat_response``."""
    undecorated = getattr(MoonshotAI.get_chat_response, "__wrapped__", None)
    return patch.object(MoonshotAI, "get_chat_response", undecorated or MoonshotAI.get_chat_response)


def _keep_all_mask(**kwargs: Any) -> list[bool]:
    return [True] * len(kwargs["conversation_messages"])


# ---------------------------------------------------------------------------
# Parent builders (real interface objects, mocked transports)
# ---------------------------------------------------------------------------


def make_telegram_parent() -> tuple[TelegramInterface, AsyncMock, list[str]]:
    """Build a real TelegramInterface over a mocked bot, with a call journal.

    Returns:
        The interface, the mocked PTB bot and the ordered event journal.
    """
    events: list[str] = []
    update = MagicMock()
    update.update_id = 1
    update.effective_user = MagicMock(is_bot=False, id=TELEGRAM_STORAGE_ID, username="tester", name="Tester")
    update.effective_chat = MagicMock(type=ChatType.PRIVATE, id=TELEGRAM_STORAGE_ID, effective_name="Test chat")
    message = MagicMock()
    message.message_id = 555
    message.message_thread_id = THREAD_ID
    message.caption = None
    message.chat = update.effective_chat
    update.effective_message = message

    context = MagicMock()
    bot = AsyncMock()
    bot.send_chat_action.side_effect = lambda *args, **kwargs: events.append("telegram:send_chat_action")
    bot.send_media_group.side_effect = lambda *args, **kwargs: events.append("telegram:send_media_group")
    bot.send_message.side_effect = lambda *args, **kwargs: events.append("telegram:send_message")
    bot.send_document.side_effect = lambda *args, **kwargs: events.append("telegram:send_document")
    bot.do_api_request.side_effect = lambda *args, **kwargs: events.append("telegram:do_api_request")
    context.bot = bot

    interface = TelegramInterface(update=update, context=context)
    return interface, bot, events


def make_stdio_parent() -> tuple[StdioInterface, list[str]]:
    """Build a real StdioInterface with recorded JSONL callbacks.

    Returns:
        The interface and the ordered event journal of wire emissions.
    """
    events: list[str] = []

    def emit(message: str) -> None:
        events.append("stdio:text")

    def attachment_emit(payload: dict[str, Any]) -> None:
        events.append("stdio:attachment")

    interface = StdioInterface(
        thread_id=THREAD_ID,
        prompt="Generate a cat picture for me.",
        context={},
        emit=emit,
        attachment_emit=attachment_emit,
    )
    return interface, events


# ---------------------------------------------------------------------------
# The shared scenario: parent loop -> delegate_task -> subagent loop ->
# generate_image (mocked provider) -> save_media -> attachments -> parent send
# ---------------------------------------------------------------------------


async def run_media_delegation_scenario(
    parent_interface: TelegramInterface | StdioInterface,
    storage_id: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> ScenarioResult:
    """Drive the full delegation scenario through the real provider tool loop.

    The parent LLM is scripted to delegate; the subagent LLM is scripted to
    call ``generate_image`` and report back; the parent then delivers the
    stored file through ``send_image`` and ends the turn with a text answer.

    Args:
        parent_interface: The real parent interface under test.
        storage_id: The parent session storage key (from the interface).
        tmp_path: Local data root for the media storage.
        monkeypatch: The pytest monkeypatch fixture.
        events: The ordered channel-event journal to append to.

    Returns:
        The observed scenario result.
    """
    monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))
    monkeypatch.setattr(gpt_settings, "filesystem_access", True)
    monkeypatch.setattr(media, "user_has_reached_images_generation_limit", AsyncMock(return_value=False))

    captured: dict[str, Any] = {}

    async def fake_generate_image(**kwargs: Any) -> list[BytesIO]:
        captured["subagent_interface"] = kwargs["interface"]
        events.append("subagent:generate_image")
        return [BytesIO(PNG_BYTES)]

    monkeypatch.setattr(media, "generate_image", fake_generate_image)

    provider = MoonshotAI(token=TEST_TOKEN)
    user = _stub_user(provider)
    db = _stub_db(user)

    step = {"n": 0}

    async def create(**kwargs: Any) -> ChatCompletion:
        step["n"] += 1
        if step["n"] == 1:
            # Parent: delegate the task.
            return _completion_with_tool_calls(
                [
                    _tool_call(
                        "delegate_task", {"prompt": DELEGATE_PROMPT, "subagent_name": "media-worker"}, "call_delegate"
                    )
                ]
            )
        if step["n"] == 2:
            # Subagent: produce media through the tool layer.
            return _completion_with_tool_calls(
                [
                    _tool_call(
                        "generate_image",
                        {"provider": "Gemini", "image_model": "gemini-image", "prompt": "a cat"},
                        "call_generate",
                    )
                ]
            )
        if step["n"] == 3:
            # Subagent: end the turn with the report.
            return _completion_with_text(SUBAGENT_REPORT)
        if step["n"] == 4:
            # Parent: deliver the subagent-produced file through its own channel.
            _, attachments = _delegate_attachments_from_wire(kwargs["messages"])
            assert len(attachments) == 1
            send_args = {"image_url": attachments[0]["payload"]}
            return _completion_with_tool_calls([_tool_call("send_image", send_args, "call_send")])
        # Parent: end the turn with the answer.
        return _completion_with_text(PARENT_ANSWER)

    create_mock = AsyncMock(side_effect=create)

    # Production delegates run through the background task manager; forcing the
    # foreground branch keeps the delegation inside the scripted turn so the
    # runner-independence of the media path is exercised deterministically.
    # Background delivery scheduling is covered by the task-manager suites.
    monkeypatch.setattr(DelegateTool, "run_in_background_by_default", False)

    with ExitStack() as stack:
        stack.enter_context(patch.object(_db_provider, "get_database", AsyncMock(return_value=db)))
        stack.enter_context(
            patch.object(MoonshotAI, "client", new_callable=PropertyMock, return_value=_cc_client(create_mock))
        )
        stack.enter_context(_no_retry_patch())
        stack.enter_context(
            patch("chibi.services.providers.provider.enforce_in_loop_budget", new=AsyncMock(side_effect=_keep_all_mask))
        )
        for prompt_patch in _prompt_patches(user):
            stack.enter_context(prompt_patch)
        response, _new_messages = await provider.get_chat_response(
            messages=[Message(role="user", content="Generate a cat picture for me.")],
            user=user,
            caller_storage_id=storage_id,
            caller_thread_id=THREAD_ID,
            model=TEST_MODEL,
            system_prompt="",
            interface=parent_interface,
        )

    delegate_result, attachments = _delegate_attachments_from_wire(create_mock.await_args_list[3].kwargs["messages"])
    media_dir = Path(application_settings.local_data_path) / "media" / str(storage_id) / str(THREAD_ID)
    return ScenarioResult(
        answer=response.answer,
        delegate_result=delegate_result,
        attachments=attachments,
        subagent_interface=captured["subagent_interface"],
        media_files=sorted(media_dir.iterdir()),
    )


def media_relative_parts(payload: str, tmp_path: Path) -> tuple[str, ...]:
    """Return the media-storage path pattern of an attachment payload."""
    return tuple(Path(payload).resolve().relative_to(tmp_path.resolve()).parts)


# ---------------------------------------------------------------------------
# Telegram parent e2e
# ---------------------------------------------------------------------------


class TestTelegramParentEndToEnd:
    """TelegramInterface parent -> delegate_task -> subagent media -> bot."""

    @pytest.mark.asyncio
    async def test_subagent_media_is_stored_and_delivered_by_parent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The produced image lands in the parent media dir and the bot receives it once."""
        interface, bot, events = make_telegram_parent()
        result = await run_media_delegation_scenario(
            parent_interface=interface,
            storage_id=interface.storage_id,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            events=events,
        )

        media_dir = tmp_path / "media" / str(TELEGRAM_STORAGE_ID) / str(THREAD_ID)
        assert result.media_files == sorted(media_dir.iterdir())
        assert len(result.media_files) == 1
        assert result.media_files[0].read_bytes() == PNG_BYTES

        assert len(result.attachments) == 1
        attachment = result.attachments[0]
        assert attachment["kind"] == "image"
        assert attachment["filename"] == "generated_image_1.png"
        assert attachment["mime_type"] == "image/png"
        assert attachment["source"] == "file"
        assert attachment["caption"] is None
        assert attachment["size"] == len(PNG_BYTES)
        assert Path(attachment["payload"]) == result.media_files[0]

        # Exactly one user-facing media send, issued by the parent only, and
        # only after the subagent produced the file.
        assert events == ["subagent:generate_image", "telegram:send_chat_action", "telegram:send_media_group"]
        assert bot.send_media_group.await_count == 1
        assert {call[0] for call in bot.method_calls} == {"send_chat_action", "send_media_group"}

        # The subagent never saw the parent's interface: a detached one was
        # constructed from the parent session identity instead.
        assert isinstance(result.subagent_interface, SubagentInterface)
        assert result.subagent_interface is not interface
        assert result.subagent_interface.delivers_to_user is False
        assert result.subagent_interface.storage_id == TELEGRAM_STORAGE_ID
        assert result.subagent_interface.thread_id == THREAD_ID

        assert result.answer == PARENT_ANSWER


# ---------------------------------------------------------------------------
# stdio parent e2e
# ---------------------------------------------------------------------------


class TestStdioParentEndToEnd:
    """StdioInterface parent -> delegate_task -> subagent media -> stdio channel."""

    @pytest.mark.asyncio
    async def test_subagent_media_is_stored_and_delivered_by_parent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The same scenario over stdio stores identically and delivers via attachment frames."""
        interface, events = make_stdio_parent()
        result = await run_media_delegation_scenario(
            parent_interface=interface,
            storage_id=interface.storage_id,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            events=events,
        )

        media_dir = tmp_path / "media" / str(IDE_STORAGE_ID) / str(THREAD_ID)
        assert result.media_files == sorted(media_dir.iterdir())
        # The subagent's original file plus the parent's delivery copy.
        assert len(result.media_files) == 2
        assert all(path.read_bytes() == PNG_BYTES for path in result.media_files)

        assert len(result.attachments) == 1
        attachment = result.attachments[0]
        assert attachment["kind"] == "image"
        assert attachment["filename"] == "generated_image_1.png"
        assert attachment["mime_type"] == "image/png"
        assert attachment["source"] == "file"
        assert attachment["caption"] is None
        assert attachment["size"] == len(PNG_BYTES)
        assert Path(attachment["payload"]) in result.media_files

        # Delivery goes through the stdio attachment channel only, from the
        # parent side, after the subagent produced the file. No Telegram bot
        # exists on this path by construction and no text fallback fired.
        assert events == ["subagent:generate_image", "stdio:attachment"]

        # The subagent never saw the parent's interface.
        assert isinstance(result.subagent_interface, SubagentInterface)
        assert result.subagent_interface is not interface
        assert result.subagent_interface.delivers_to_user is False
        assert result.subagent_interface.storage_id == IDE_STORAGE_ID
        assert result.subagent_interface.thread_id == THREAD_ID

        assert result.answer == PARENT_ANSWER


# ---------------------------------------------------------------------------
# Runner-independence: both parents behave identically
# ---------------------------------------------------------------------------


class TestRunnerIndependence:
    """The media path is byte-identical regardless of the parent runner."""

    @pytest.mark.asyncio
    async def test_both_parents_produce_identical_storage_and_payload_shape(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Storage pattern and attachments payload are the same for both runners."""
        telegram_interface, _bot, telegram_events = make_telegram_parent()
        telegram_result = await run_media_delegation_scenario(
            parent_interface=telegram_interface,
            storage_id=telegram_interface.storage_id,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            events=telegram_events,
        )
        stdio_interface, stdio_events = make_stdio_parent()
        stdio_result = await run_media_delegation_scenario(
            parent_interface=stdio_interface,
            storage_id=stdio_interface.storage_id,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            events=stdio_events,
        )

        # Identical payload shape and identical semantic field values.
        payload_keys = {"kind", "mime_type", "filename", "size", "source", "payload", "caption"}
        assert set(telegram_result.attachments[0]) == payload_keys
        assert set(stdio_result.attachments[0]) == payload_keys
        for key in ("kind", "mime_type", "filename", "size", "source", "caption"):
            assert telegram_result.attachments[0][key] == stdio_result.attachments[0][key]

        # Identical storage path pattern: media/<storage_id>/<thread_id>/.
        assert media_relative_parts(telegram_result.attachments[0]["payload"], tmp_path) == (
            "media",
            str(TELEGRAM_STORAGE_ID),
            str(THREAD_ID),
            telegram_result.attachments[0]["payload"].rsplit("/", 1)[-1],
        )
        assert media_relative_parts(stdio_result.attachments[0]["payload"], tmp_path) == (
            "media",
            str(IDE_STORAGE_ID),
            str(THREAD_ID),
            stdio_result.attachments[0]["payload"].rsplit("/", 1)[-1],
        )

        # Identical delegation result shape: the report plus exactly one
        # attachment entry carrying the same keys.
        assert set(telegram_result.delegate_result) == {"response", "attachments"}
        assert set(stdio_result.delegate_result) == {"response", "attachments"}
        assert len(telegram_result.delegate_result["attachments"]) == 1
        assert len(stdio_result.delegate_result["attachments"]) == 1


# ---------------------------------------------------------------------------
# Negative safety: a subagent cannot reach the user channel
# ---------------------------------------------------------------------------


class TestSubagentSafetyAcrossRunners:
    """Direct delivery attempts from the subagent layer never reach the user."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent_kind", ["telegram", "stdio"])
    async def test_subagent_delivery_attempts_raise_and_reach_nothing(
        self, parent_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """send_image/send_audio/text_to_speech attempts raise and the channel stays silent."""
        monkeypatch.setattr(gpt_settings, "filesystem_access", True)
        source = tmp_path / "cat.png"
        source.write_bytes(PNG_BYTES)

        bot: AsyncMock | None = None
        events: list[str]
        parent: TelegramInterface | StdioInterface
        if parent_kind == "telegram":
            parent, bot, events = make_telegram_parent()
        else:
            parent, events = make_stdio_parent()

        subagent = SubagentInterface(user_id=parent.user_id, storage_id=parent.storage_id, thread_id=parent.thread_id)

        with pytest.raises(NotImplementedError):
            await SendImageTool.function(image_url=str(source), interface=subagent)
        with pytest.raises(ToolException, match="parent-only"):
            await media.TextToSpeechTool.function(text="hello", interface=subagent)
        with pytest.raises(NotImplementedError):
            await subagent.send_images([str(source)])
        with pytest.raises(NotImplementedError):
            await subagent.send_audio(b"audio-bytes")
        with pytest.raises(NotImplementedError):
            await subagent.send_message("direct text")

        if bot is not None:
            assert bot.method_calls == []
        assert events == []
        assert not (tmp_path / "media").exists()
