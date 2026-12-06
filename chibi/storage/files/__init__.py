from .file_storage import FileStorage
from .local_storage import LocalFileStorage
from .telegram_storage import TelegramFileStorage

__all__ = [
    "FileStorage",
    "LocalFileStorage",
    "TelegramFileStorage",
]

from chibi.config import application_settings
from chibi.interfaces.interface import UserInterface
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.interfaces.telegram_interface import TelegramInterface


def get_file_storage(interface: UserInterface) -> FileStorage:
    """Build the file storage for the requesting interface.

    Interactive Telegram requests use the interface-bound bot. Detached
    sub-agent requests get an identity-bound storage with a lazy bot
    resolver, so read-only document access (vision, OCR, text reads) works
    without propagating the parent's live interface.

    Args:
        interface: Interface of the current request.

    Returns:
        The file storage bound to the requester's identity.

    Raises:
        ValueError: If the configured storage backend or the interface type
            is not supported.
    """
    if application_settings.selected_file_storage != "telegram":
        raise ValueError(f"Unsupported file storage: {application_settings.selected_file_storage}.")
    if isinstance(interface, TelegramInterface):
        return TelegramFileStorage(user_id=interface.user_id, bot=interface.context.bot)
    if isinstance(interface, SubagentInterface):
        return TelegramFileStorage(user_id=interface.user_id, bot_resolver=interface.resolve_bot)
    raise ValueError(f"Unsupported user interface type: {type(interface).__name__}.")
