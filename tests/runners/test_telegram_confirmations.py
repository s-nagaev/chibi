"""Tests for the two-step confirmations of /reset and /drop_thread."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import chibi.config  # noqa: F401 — must import before chibi.constants (circular import when run standalone)
from chibi.constants import UserAction, UserContext
from chibi.runners.telegram import ChibiBot, _clear_pending_confirmation

RESET_WARNING = (
    "⚠️ This will delete your conversation context. "
    "Confirm with /reset_confirm, or send any message to cancel."
)
DROP_THREAD_WARNING = (
    "⚠️ Delete the current thread '{name}'? "
    "Confirm with /drop_thread_confirm, or send any message to cancel."
)


def make_update(text: str) -> MagicMock:
    """Build a mocked Telegram update carrying a text message.

    Args:
        text: The message text (typically a command).

    Returns:
        The mocked Update object.
    """
    update = MagicMock()
    update.update_id = 1
    update.effective_user = MagicMock(is_bot=False, id=42, username="tester", name="Tester")
    update.effective_chat = MagicMock(type="private", id=42, effective_name="Test chat")
    message = MagicMock()
    message.text = text
    message.voice = None
    message.reply_text = AsyncMock()
    message.chat = update.effective_chat
    update.effective_message = message
    return update


def make_context(action: UserAction | None = None) -> MagicMock:
    """Build a mocked PTB callback context with an optional pending action.

    Args:
        action: The pending UserAction to pre-set, or None for a clean state.

    Returns:
        The mocked Context object.
    """
    context = MagicMock()
    context.bot = MagicMock(id=999, first_name="Chibi", username="chibibot")
    context.user_data = {}
    if action is not None:
        context.user_data[UserContext.ACTION] = action
    return context


@pytest.fixture()
def allowance_settings():
    """Patch the Telegram settings consulted by the allowance decorator.

    Yields:
        The mocked settings object.
    """
    with patch("chibi.utils.telegram.telegram_settings") as settings:
        settings.users_whitelist = {"tester"}
        settings.groups_whitelist = set()
        settings.allow_bots = False
        settings.message_for_disallowed_users = "not allowed"
        yield settings


@pytest.fixture()
def confirm_mocks():
    """Patch the heavy dependencies of the confirmation handlers.

    Yields:
        A dict of the patched mocks: task_manager, handle_reset,
        handle_drop_thread and TelegramInterface.
    """
    with (
        patch("chibi.runners.telegram.task_manager") as task_manager,
        patch("chibi.runners.telegram.handle_reset", new_callable=MagicMock) as handle_reset,
        patch("chibi.runners.telegram.handle_drop_thread", new_callable=MagicMock) as handle_drop_thread,
        patch("chibi.runners.telegram.TelegramInterface") as interface_cls,
    ):
        interface = interface_cls.return_value
        interface.storage_id = 42
        interface.thread_id = 7
        yield {
            "task_manager": task_manager,
            "handle_reset": handle_reset,
            "handle_drop_thread": handle_drop_thread,
            "interface": interface,
        }


class TestResetConfirmation:
    """Two-step /reset confirmation flow."""

    @pytest.mark.usefixtures("allowance_settings")
    async def test_reset_sets_pending_and_warns(self, confirm_mocks) -> None:
        """/reset only arms the pending state and warns; nothing is wiped."""
        update = make_update("/reset")
        context = make_context()

        await ChibiBot.reset(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert context.user_data[UserContext.ACTION] == UserAction.CONFIRM_RESET
        update.effective_message.reply_text.assert_awaited_once_with(RESET_WARNING)
        confirm_mocks["task_manager"].run_task.assert_not_called()

    @pytest.mark.usefixtures("allowance_settings")
    async def test_reset_confirm_without_pending_does_nothing(self, confirm_mocks) -> None:
        """/reset_confirm without a pending state is a harmless no-op."""
        update = make_update("/reset_confirm")
        context = make_context()

        await ChibiBot.reset_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        update.effective_message.reply_text.assert_awaited_once_with("Nothing to confirm.")
        confirm_mocks["task_manager"].run_task.assert_not_called()

    @pytest.mark.usefixtures("allowance_settings")
    async def test_reset_confirm_executes_reset_and_clears_pending(self, confirm_mocks) -> None:
        """/reset_confirm consumes the pending state and runs the real reset."""
        update = make_update("/reset_confirm")
        context = make_context(action=UserAction.CONFIRM_RESET)

        await ChibiBot.reset_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert context.user_data[UserContext.ACTION] == UserAction.NONE
        confirm_mocks["task_manager"].run_task.assert_called_once()
        kwargs = confirm_mocks["task_manager"].run_task.call_args.kwargs
        assert kwargs["user_id"] == -1
        assert kwargs["coro"] is confirm_mocks["handle_reset"].return_value
        confirm_mocks["handle_reset"].assert_called_once_with(interface=confirm_mocks["interface"])

    @pytest.mark.usefixtures("allowance_settings")
    async def test_reset_confirm_ignores_other_pending_action(self, confirm_mocks) -> None:
        """A pending /drop_thread confirmation must not be consumed by /reset_confirm."""
        update = make_update("/reset_confirm")
        context = make_context(action=UserAction.CONFIRM_DROP_THREAD)

        await ChibiBot.reset_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        update.effective_message.reply_text.assert_awaited_once_with("Nothing to confirm.")
        confirm_mocks["task_manager"].run_task.assert_not_called()
        assert context.user_data[UserContext.ACTION] == UserAction.CONFIRM_DROP_THREAD


class TestDropThreadConfirmation:
    """Two-step /drop_thread confirmation flow (with legacy confirm-args form)."""

    @pytest.mark.usefixtures("allowance_settings")
    async def test_drop_thread_without_confirm_sets_pending(self, confirm_mocks) -> None:
        """/drop_thread arms the pending state and names the thread."""
        update = make_update("/drop_thread")
        context = make_context()

        with patch("chibi.runners.telegram.get_thread_name", new=AsyncMock(return_value="My Thread")):
            await ChibiBot.drop_thread(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert context.user_data[UserContext.ACTION] == UserAction.CONFIRM_DROP_THREAD
        update.effective_message.reply_text.assert_awaited_once_with(
            DROP_THREAD_WARNING.format(name="My Thread")
        )
        confirm_mocks["task_manager"].run_task.assert_not_called()

    @pytest.mark.usefixtures("allowance_settings")
    async def test_drop_thread_without_name_falls_back_to_thread_id(self, confirm_mocks) -> None:
        """When no stored name exists, the thread id is shown instead."""
        update = make_update("/drop_thread")
        context = make_context()

        with patch("chibi.runners.telegram.get_thread_name", new=AsyncMock(return_value=None)):
            await ChibiBot.drop_thread(self=None, update=update, context=context)  # type: ignore[arg-type]

        update.effective_message.reply_text.assert_awaited_once_with(DROP_THREAD_WARNING.format(name="7"))

    @pytest.mark.usefixtures("allowance_settings")
    async def test_legacy_confirm_arg_still_drops_immediately(self, confirm_mocks) -> None:
        """/drop_thread confirm keeps working without the pending state."""
        update = make_update("/drop_thread confirm")
        context = make_context()

        await ChibiBot.drop_thread(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert UserContext.ACTION not in context.user_data
        confirm_mocks["task_manager"].run_task.assert_called_once()
        kwargs = confirm_mocks["task_manager"].run_task.call_args.kwargs
        assert kwargs["user_id"] == 42
        assert kwargs["thread_id"] == 7
        assert kwargs["coro"] is confirm_mocks["handle_drop_thread"].return_value
        confirm_mocks["handle_drop_thread"].assert_called_once_with(
            interface=confirm_mocks["interface"], args=["confirm"]
        )

    @pytest.mark.usefixtures("allowance_settings")
    async def test_drop_thread_confirm_without_pending_does_nothing(self, confirm_mocks) -> None:
        """/drop_thread_confirm without a pending state is a harmless no-op."""
        update = make_update("/drop_thread_confirm")
        context = make_context()

        await ChibiBot.drop_thread_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        update.effective_message.reply_text.assert_awaited_once_with("Nothing to confirm.")
        confirm_mocks["task_manager"].run_task.assert_not_called()

    @pytest.mark.usefixtures("allowance_settings")
    async def test_drop_thread_confirm_executes_drop_and_clears_pending(self, confirm_mocks) -> None:
        """/drop_thread_confirm consumes the pending state and drops the thread."""
        update = make_update("/drop_thread_confirm")
        context = make_context(action=UserAction.CONFIRM_DROP_THREAD)

        await ChibiBot.drop_thread_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert context.user_data[UserContext.ACTION] == UserAction.NONE
        confirm_mocks["task_manager"].run_task.assert_called_once()
        kwargs = confirm_mocks["task_manager"].run_task.call_args.kwargs
        assert kwargs["user_id"] == 42
        assert kwargs["thread_id"] == 7
        assert kwargs["coro"] is confirm_mocks["handle_drop_thread"].return_value
        confirm_mocks["handle_drop_thread"].assert_called_once_with(
            interface=confirm_mocks["interface"], confirmed=True
        )

    @pytest.mark.usefixtures("allowance_settings")
    async def test_drop_thread_confirm_ignores_other_pending_action(self, confirm_mocks) -> None:
        """A pending /reset confirmation must not be consumed by /drop_thread_confirm."""
        update = make_update("/drop_thread_confirm")
        context = make_context(action=UserAction.CONFIRM_RESET)

        await ChibiBot.drop_thread_confirm(self=None, update=update, context=context)  # type: ignore[arg-type]

        update.effective_message.reply_text.assert_awaited_once_with("Nothing to confirm.")
        confirm_mocks["task_manager"].run_task.assert_not_called()
        assert context.user_data[UserContext.ACTION] == UserAction.CONFIRM_RESET


class TestPendingConfirmationCancellation:
    """Any other command or message cancels a pending confirmation."""

    @pytest.mark.parametrize("pending_action", [UserAction.CONFIRM_RESET, UserAction.CONFIRM_DROP_THREAD])
    async def test_other_command_cancels_pending(self, pending_action: UserAction) -> None:
        """A random command clears the pending confirmation state."""
        update = make_update("/help")
        context = make_context(action=pending_action)

        await _clear_pending_confirmation(update=update, context=context)

        assert context.user_data[UserContext.ACTION] == UserAction.NONE

    @pytest.mark.parametrize(
        "command",
        ["/reset_confirm", "/reset_confirm@chibibot", "/drop_thread_confirm", "/drop_thread_confirm@chibibot"],
    )
    async def test_confirmation_commands_are_not_cleared_by_guard(self, command: str) -> None:
        """The guard must leave the pending state intact for the confirm commands."""
        update = make_update(command)
        context = make_context(action=UserAction.CONFIRM_RESET)

        await _clear_pending_confirmation(update=update, context=context)

        assert context.user_data[UserContext.ACTION] == UserAction.CONFIRM_RESET

    async def test_guard_without_pending_is_noop(self) -> None:
        """The guard does not write anything when there is no pending state."""
        update = make_update("/help")
        context = make_context()

        await _clear_pending_confirmation(update=update, context=context)

        assert UserContext.ACTION not in context.user_data

    @pytest.mark.usefixtures("allowance_settings")
    async def test_prompt_message_cancels_pending(self, confirm_mocks) -> None:
        """A plain text message cancels the pending confirmation and is processed."""
        update = make_update("hello there")
        context = make_context(action=UserAction.CONFIRM_RESET)

        with (
            patch("chibi.runners.telegram.handle_user_prompt", new_callable=MagicMock) as handle_user_prompt,
            patch("chibi.runners.telegram.get_telegram_chat", return_value=update.effective_chat),
        ):
            await ChibiBot.prompt(self=None, update=update, context=context)  # type: ignore[arg-type]

        assert context.user_data[UserContext.ACTION] == UserAction.NONE
        confirm_mocks["task_manager"].run_task.assert_called_once()
        kwargs = confirm_mocks["task_manager"].run_task.call_args.kwargs
        assert kwargs["user_id"] == 42
        assert kwargs["thread_id"] == 7
        assert kwargs["coro"] is handle_user_prompt.return_value
        handle_user_prompt.assert_called_once_with(interface=confirm_mocks["interface"])
