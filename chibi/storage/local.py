import os
import pickle
import time
from pathlib import Path

from loguru import logger

from chibi.config import gpt_settings
from chibi.models import Message, User
from chibi.storage.abstract import Database


class LocalStorage(Database):
    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        Path(storage_path).mkdir(parents=True, exist_ok=True)
        logger.info("Local storage initialized.")

    def _get_storage_filename(self, user_id: int) -> str:
        return os.path.join(self.storage_path, f"{user_id}.pkl")

    async def save_user(self, user: User) -> None:
        """Persist the whole user record atomically.

        The pickle is written to a temp file first and moved into place with
        ``os.replace``: a reader (or a process kill mid-write) can never see
        a truncated file. There is no ``await`` between opening the temp
        file and the replace, so two interleaved saves cannot collide on the
        temp name under the single-threaded event loop.

        Args:
            user: The user to persist.
        """
        filename = self._get_storage_filename(user.id)
        tmp_filename = f"{filename}.tmp"
        with open(tmp_filename, "wb") as f:
            pickle.dump(user.model_dump(), f)
        os.replace(tmp_filename, filename)

    async def create_user(self, user_id: int) -> User:
        user = User(id=user_id)
        await self.save_user(user=user)
        return user

    async def get_user(self, user_id: int) -> User | None:
        filename = self._get_storage_filename(user_id)
        user = None
        if not os.path.exists(filename):
            return None
        with open(filename, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            user = User(**data)
        if isinstance(data, User):
            user = User(**data.model_dump())
        if user:
            current_time = time.time()
            if hasattr(user, "images"):
                user.images = [img for img in user.images if img.expire_at > current_time]
            if hasattr(user, "videos"):
                user.videos = [video for video in user.videos if video.expire_at > current_time]
            return user

        return None

    async def add_message(self, user: User, message: Message, ttl: int | None = None, thread_id: int = 0) -> None:
        user_refreshed = await self.get_or_create_user(user_id=user.id)
        expire_at = time.time() + ttl if ttl else None

        message.expire_at = expire_at
        if thread_id:
            if thread_id not in user_refreshed.thread_messages_map:
                user_refreshed.thread_messages_map[thread_id] = []
            user_refreshed.thread_messages_map[thread_id].append(message)
        else:
            user_refreshed.messages.append(message)
        await self.save_user(user_refreshed)

    async def get_messages(self, user: User, thread_id: int = 0) -> list[dict[str, str]]:
        """Read the stored history of a thread.

        When messages are kept forever (``messages_ttl == 0``), records that
        still carry a past ``expire_at`` from an earlier finite configuration
        are returned as well: under an eternal-storage setting their expiry is
        void.

        Args:
            user: The user whose history is read.
            thread_id: The thread identifier (0 for the main thread).

        Returns:
            The messages of the thread as raw role/content dicts.
        """
        user_refreshed = await self.get_or_create_user(user_id=user.id)

        if thread_id:
            messages = user_refreshed.thread_messages_map.get(thread_id, [])
        else:
            messages = user_refreshed.messages

        if gpt_settings.messages_ttl == 0:
            kept_messages = messages
        else:
            current_time = time.time()
            kept_messages = [msg for msg in messages if msg.expire_at is None or msg.expire_at > current_time]

        return [msg.model_dump(exclude={"expire_at", "id"}) for msg in kept_messages]

    async def drop_messages(self, user: User, thread_id: int = 0) -> None:
        """Delete the stored messages of a thread.

        Args:
            user: The user whose messages are deleted.
            thread_id: The thread identifier (0 for the main thread).
        """
        user_refreshed = await self.get_or_create_user(user_id=user.id)
        if thread_id:
            user_refreshed.thread_messages_map.pop(thread_id, None)
        else:
            user_refreshed.messages = []
        await self.save_user(user_refreshed)
