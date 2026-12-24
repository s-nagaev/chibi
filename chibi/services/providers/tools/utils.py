import asyncio
import json
import urllib.parse
from collections.abc import Awaitable, Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypedDict, TypeVar, Unpack

import httpx
from cachetools import TTLCache
from fake_useragent import UserAgent
from httpx import Response
from loguru import logger

from chibi.config import gpt_settings
from chibi.constants import get_sub_executor_prompt
from chibi.exceptions import AttachmentValidationError
from chibi.interfaces.interface import UserInterface
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.models import AttachmentKind, AttachmentMeta, Message, ModelsUnavailableError
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema
from chibi.services.failover import (
    FailoverPair,
    FailoverTrigger,
    failover_failure_message,
    failover_warning_message,
    run_with_failover,
)
from chibi.services.providers.tools.exceptions import ToolException
from chibi.storage.abstract import Database
from chibi.storage.attachments import attachment_dir
from chibi.storage.database import inject_database
from chibi.utils.app import SingletonMeta
from chibi.utils.dates import now_local

if TYPE_CHECKING:
    from chibi.services.providers.provider import Provider

P = ParamSpec("P")
R = TypeVar("R")

ua_generator = UserAgent()


class AdditionalOptions(TypedDict, total=False):
    user_id: int | None
    caller_model: str
    caller_provider: str
    caller_storage_id: int
    caller_thread_id: int
    interface: UserInterface | None


def delivers_to_user(interface: UserInterface | None) -> bool:
    """Report whether an interface may deliver content to the user.

    Args:
        interface: The interface of the current request, or None.

    Returns:
        False only for detached interfaces (e.g. sub-agents) whose delivery
        channels are structurally closed; None and every normal interface
        report True.
    """
    if interface is None:
        return True
    return bool(getattr(interface, "delivers_to_user", True))


def require_delivering_interface(interface: UserInterface, tool_name: str) -> None:
    """Reject parent-only tools on detached interfaces.

    Args:
        interface: The interface resolved from the tool invocation.
        tool_name: Name of the tool, for the error message.

    Raises:
        ToolException: If the interface cannot deliver to the user.
    """
    if not delivers_to_user(interface):
        raise ToolException(
            f"Tool '{tool_name}' is parent-only: subagents cannot deliver to the user. "
            "Report the result (or the saved file path) to the parent model instead."
        )


async def resolve_media_bytes(source: bytes | BytesIO | str) -> bytes:
    """Resolve generated media into raw bytes.

    Args:
        source: Raw bytes, an ``http(s)`` URL, a local file path or a
            ``BytesIO`` buffer produced by a media-generation service.

    Returns:
        The raw media bytes.

    Raises:
        ToolException: If a URL cannot be downloaded or a path does not
            point to an existing file.
    """
    if isinstance(source, BytesIO):
        return source.getvalue()
    if isinstance(source, bytes):
        return source
    if is_remote_url(source):
        data = await download(source)
        if data is None:
            raise ToolException(f"Failed to download generated media from {source}")
        return data
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ToolException(f"Generated media file not found: {path}")
    return await read_local_file(path)


async def store_media(
    interface: UserInterface,
    data: bytes,
    filename: str | None,
    mime_type: str | None,
    kind: AttachmentKind,
) -> dict[str, Any]:
    """Persist media on a detached interface and describe the saved file.

    Args:
        interface: Detached interface (``delivers_to_user == False``) whose
            ``save_media`` writes into the parent session's media storage.
        data: Raw media bytes to persist.
        filename: Display filename hint.
        mime_type: Known MIME type hint.
        kind: Presentation kind of the media.

    Returns:
        The documented result dict with ``delivered: False`` so the parent
        model learns where the file is and that it must deliver it itself.
    """
    meta = await interface.save_media(data=data, filename=filename, mime_type=mime_type, kind=kind)
    return {
        "path": meta.path,
        "filename": meta.filename,
        "mime_type": meta.mime_type,
        "kind": meta.kind,
        "size": meta.size,
        "delivered": False,
        "note": "Media was saved for the parent model to deliver; subagents cannot message the user.",
    }


def media_meta_payload(meta: AttachmentMeta | dict[str, Any]) -> dict[str, Any]:
    """Convert an attachment metadata item into a plain tool-result dict.

    Pydantic objects must never reach a tool result: the provider layer
    renders tool responses with ``json.dumps(default=str)``, which would turn
    an ``AttachmentMeta`` into its repr instead of the documented keys.

    Args:
        meta: An ``AttachmentMeta`` returned by a delivering
            ``interface.send_images`` call, or the plain dict produced by
            :func:`store_media` on a detached interface.

    Returns:
        A plain JSON-serializable dict with the fixed key order ``path``,
        ``filename``, ``mime_type``, ``size``, ``kind``, ``delivered``. A
        ``store_media`` dict keeps ``delivered: False`` and its trailing
        ``note``.
    """
    if isinstance(meta, AttachmentMeta):
        return {
            "path": meta.path,
            "filename": meta.filename,
            "mime_type": meta.mime_type,
            "size": meta.size,
            "kind": meta.kind,
            "delivered": True,
        }
    payload: dict[str, Any] = {
        "path": meta["path"],
        "filename": meta["filename"],
        "mime_type": meta["mime_type"],
        "size": meta["size"],
        "kind": meta["kind"],
        "delivered": False,
    }
    if "note" in meta:
        payload["note"] = meta["note"]
    return payload


async def deliver_or_store_media(
    interface: UserInterface,
    deliver: Callable[[], Awaitable[None]],
    data: bytes,
    filename: str | None,
    mime_type: str | None,
    kind: AttachmentKind,
    detail: str,
) -> dict[str, Any]:
    """Uniform media-tool ending: deliver to the user or persist for the parent.

    Args:
        interface: The interface resolved from the tool invocation.
        deliver: Zero-argument coroutine that performs the existing
            user-facing delivery (``interface.send_*``) when allowed.
        data: Raw media bytes to persist on the detached path.
        filename: Display filename hint for the saved file.
        mime_type: Known MIME type hint for the saved file.
        kind: Presentation kind of the media.
        detail: Confirmation message returned on the delivering path.

    Returns:
        ``{"detail": ...}`` after a successful delivery, or the documented
        saved-file dict with ``delivered: False`` when nothing may be sent.
    """
    if delivers_to_user(interface):
        await deliver()
        return {"detail": detail}
    return await store_media(interface=interface, data=data, filename=filename, mime_type=mime_type, kind=kind)


def resolve_session_context(**kwargs: Unpack[AdditionalOptions]) -> tuple[int, int]:
    """Resolve the current session identity from a tool-invocation payload.

    Resolution order: ``interface.storage_id``/``interface.thread_id`` first,
    then the scalar ``caller_storage_id``/``caller_thread_id`` options injected
    by providers (used when no interface travels with the call, e.g. inside
    sub-agent requests).

    Args:
        kwargs: The additional-options payload of a tool invocation.

    Returns:
        A ``(storage_id, thread_id)`` pair identifying the originating session.

    Raises:
        ValueError: If neither an interface nor both caller identity options
            are available.
    """
    interface = kwargs.get("interface")
    if interface is not None:
        return interface.storage_id, interface.thread_id

    storage_id = kwargs.get("caller_storage_id")
    thread_id = kwargs.get("caller_thread_id")
    if storage_id is None or thread_id is None:
        raise ValueError(
            "No session context available: this function requires either an interface "
            "or caller_storage_id/caller_thread_id to be automatically provided."
        )
    return storage_id, thread_id


def _generate_google_search_referrer(target_url: str) -> str:
    """Generates a fake Google search referrer URL for a given target URL.

    This helps simulate traffic coming from a Google search result link,
    which can sometimes affect how websites serve content.

    Args:
        target_url: The URL that the fake referrer should point to.

    Returns:
        A string representing the generated Google referrer URL.
    """
    encoded_target_url = urllib.parse.quote(target_url, safe="")

    fake_ved = "2ahUKEwj_0sL5yPaFAxW_FRAIHeYxBpUQwgF6BAgGEAA"
    fake_opi = "89974493"

    referrer = (
        f"https://www.google.com/url?sa=t&rct=j&q={encoded_target_url}&esrc=s&source=web&"
        f"cd=1&cad=rja&uact=8&ved={fake_ved}&url={encoded_target_url}&opi={fake_opi}"
    )

    return referrer


async def _get_url(url: str) -> Response:
    """Fetch content from a given URL.

    It uses configured proxy, retries, and timeout settings from gpt_settings,
    and includes various headers including a generated Google referrer and a
    random User-Agent to mimic a real browser request.

    Args:
        url: The URL to fetch content from.

    Returns:
        An httpx.Response object containing the response from the URL.

    Raises:
        Httpx exceptions if the request fails (e.g., network errors).
    """
    transport = httpx.AsyncHTTPTransport(retries=gpt_settings.retries, proxy=gpt_settings.proxy)
    headers: dict[str, str] = {
        "User-Agent": ua_generator.random,
        "Referer": _generate_google_search_referrer(target_url=url),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,"
            "image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7"
        ),
        "Accept-Encoding": "gzip, deflate",
        "Accept-Language": "en-US,en;q=0.8",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-User": "?1",
    }
    async with httpx.AsyncClient(
        transport=transport, timeout=gpt_settings.timeout, proxy=gpt_settings.proxy, follow_redirects=True
    ) as client:
        return await client.get(url=url, headers=headers)


def _log_subagent_fallback(trigger: FailoverTrigger, pair: FailoverPair) -> None:
    """Log a sub-agent fallback warning (log-only notification path).

    A sub-agent request has no interface by design, so the same message the
    master path would deliver to the chat is written to the log instead.

    Args:
        trigger: The trigger that fired the fallback.
        pair: The (provider, model) pair about to be attempted.
    """
    warning = failover_warning_message(trigger=trigger, fallback=pair)
    logger.warning(f"Failover[subagent] (chat notification unavailable): {warning}")


def _log_subagent_failure(trigger: FailoverTrigger, fallback_targets: list[FailoverPair]) -> None:
    """Log the sub-agent final honest-failure message (log-only path).

    Args:
        trigger: The last trigger that fired.
        fallback_targets: The fallback pairs that were actually attempted.
    """
    failure = failover_failure_message(trigger=trigger, fallback_targets=fallback_targets)
    logger.warning(f"Failover[subagent] (chat notification unavailable): {failure}")


@inject_database
async def get_sub_agent_response(
    db: Database,
    user_id: int,
    prompt: str,
    model_name: str,
    provider_name: str,
    caller_storage_id: int,
    caller_thread_id: int,
    tool_interface: SubagentInterface | None = None,
) -> ChatResponseSchema:
    """Run a one-shot sub-agent request sharing the parent turn's session context.

    The parent's ``(storage_id, thread_id)`` travels both into the sub-agent's
    own LLM request (so its system prompt advertises the same effective working
    directory as the parent thread) and into every tool invocation the sub-agent
    issues (via ``caller_storage_id``/``caller_thread_id``), so tools like
    ``set_working_dir`` mutate the same thread-scoped slot. The parent's
    interface object is deliberately NOT propagated to avoid reentrancy;
    instead a detached :class:`SubagentInterface` may be supplied, which is
    injected into the tool layer only (``tool_context["interface"]``) while
    the LLM-loop seams keep seeing ``interface=None``.

    Args:
        db: The database instance.
        user_id: The storage ID of the user.
        prompt: The task prompt for the sub-agent.
        model_name: The LLM model the sub-agent should use.
        provider_name: The LLM provider the sub-agent should use.
        caller_storage_id: Parent session storage ID, or None when unknown.
        caller_thread_id: Parent session thread ID, or None when unknown.
        tool_interface: Optional detached interface for the tool layer;
            carries parent identity, cannot deliver to the user.

    Returns:
        The sub-agent chat response.
    """
    user = await db.get_or_create_user(user_id=user_id)
    provider: Provider | None = user.providers.get(provider_name=provider_name)

    if not provider:
        raise ValueError(f"No provider with name '{provider_name}' found.")

    user_prompt = {
        "user_type": "llm",
        "current_working_dir": user.get_effective_working_dir(caller_thread_id),
        "prompt": prompt,
        "datetime_now": now_local().strftime("%Y-%m-%d %H:%M:%S %Z%z"),
    }

    user_message = Message(role="user", content=json.dumps(user_prompt))
    conversation_messages = [
        user_message,
    ]

    # Notification wiring (failover_notification task). DECISION (log-only):
    # a sub-agent request has NO interface by design (the parent's interface
    # object is deliberately not propagated to avoid reentrancy), and there
    # is no facility to deliver a chat message from (storage_id, thread_id)
    # alone — the chat/send layer lives in the runner-side interface objects.
    # So subagent fallbacks are reported to the log with the exact same
    # message the master path would send to the chat; the parent chat still
    # sees the sub-agent's own honest failure if every step is exhausted.
    chat_response = (
        await run_with_failover(
            role="subagent",
            user=user,
            primary_provider=provider,
            model=model_name,
            call=lambda failover_provider, failover_model: failover_provider.get_chat_response(
                messages=conversation_messages,
                user=user,
                model=failover_model,
                system_prompt=get_sub_executor_prompt(gpt_settings.filesystem_access),
                caller_storage_id=caller_storage_id,
                caller_thread_id=caller_thread_id,
                tool_interface=tool_interface,
            ),
            on_fallback=_log_subagent_fallback,
            on_failure=_log_subagent_failure,
        )
    ).response
    assert chat_response is not None  # Type narrowing for mypy: a returned walk always carries a response
    return chat_response


def is_remote_url(value: str) -> bool:
    """Report whether a tool argument is an http(s) URL rather than a local path.

    Args:
        value: The raw tool argument value.

    Returns:
        True when the value carries an explicit http or https scheme.
    """
    return value.startswith(("http://", "https://"))


def is_managed_media_path(interface: UserInterface | None, path: str) -> bool:
    """Report whether a path belongs to this session's own managed media store.

    The managed media store is the only local directory a model is allowed to
    reference without ``gpt_settings.filesystem_access``: it only holds
    artifacts the agent itself produced for the current session.

    Args:
        interface: Interface of the current tool invocation, or None when no
            session identity travels with the call.
        path: Raw path supplied by the model (absolute, relative or tilde).

    Returns:
        True only when the canonical path lies inside
        ``<local_data_path>/media/<storage_id>/<thread_id>/`` of the
        interface's own session. A missing session identity, an unsafe
        storage id, a path in another thread or another storage, and a
        symlink whose target resolves outside that directory all return
        False.
    """
    if interface is None:
        return False
    try:
        storage_id = str(interface.storage_id)
        thread_id = int(interface.thread_id)
    except (AttributeError, TypeError, ValueError):
        return False
    try:
        media_dir = attachment_dir("media", storage_id, thread_id).resolve()
        candidate = Path(path).expanduser().resolve()
    except (AttachmentValidationError, OSError, RuntimeError, ValueError):
        return False
    if candidate == media_dir:
        return False
    return candidate.is_relative_to(media_dir)


def resolve_existing_file(path_str: str) -> Path:
    """Resolve a local path to an existing regular file without any access gate.

    Only for callers that already established that the path may be read
    (e.g. :func:`is_managed_media_path` or an enabled ``filesystem_access``).

    Args:
        path_str: Absolute, relative or tilde-expanded filesystem path.

    Returns:
        The fully resolved path to an existing regular file.

    Raises:
        ToolException: If the path does not point to an existing file.
    """
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise ToolException(f"File not found: {path}")
    return path


def resolve_local_file(path_str: str) -> Path:
    """Resolve a tool-supplied local path to an existing file, gated by filesystem access.

    Local-file access is allowed only when ``gpt_settings.filesystem_access`` is
    enabled, mirroring the permission model of ``AnalyzeImageTool``.

    Args:
        path_str: Absolute, relative or tilde-expanded filesystem path.

    Returns:
        The fully resolved path to an existing regular file.

    Raises:
        PermissionError: If ``gpt_settings.filesystem_access`` is disabled.
        ToolException: If the path does not point to an existing file.
    """
    if not gpt_settings.filesystem_access:
        raise PermissionError("Filesystem access is disabled. Enable it (FILESYSTEM_ACCESS=true) to send local files.")
    return resolve_existing_file(path_str)


async def read_local_file(path: Path) -> bytes:
    """Read a local file's bytes off the event loop thread.

    Args:
        path: Resolved path to an existing file.

    Returns:
        The raw file bytes.
    """
    return await asyncio.to_thread(path.read_bytes)


async def download(url: str) -> bytes | None:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=90.0)  # TODO: move timeout to settings or use one of existent
            response.raise_for_status()
            data = response.content
            logger.log("TOOL", f"Downloaded data from URL {url}: {len(data)} bytes")
            return data
    except Exception as e:
        logger.error(f"Failed to download file from {url}: {e}")
    return None


class CallTracker(metaclass=SingletonMeta):
    def __init__(self, ttl: int = 60) -> None:
        self._calls: TTLCache = TTLCache(maxsize=3000, ttl=ttl)

    @staticmethod
    def _make_key(model_name: str, tool_name: str, serializable_kwargs: dict[str, Any]) -> str:
        kwargs_str = json.dumps(serializable_kwargs, sort_keys=True, default=str)
        return f"{tool_name}_{model_name}:{sha256(kwargs_str.encode()).hexdigest()[:16]}"

    def track(self, model_name: str, tool_name: str, serializable_kwargs: dict[str, Any]) -> int:
        key = self._make_key(model_name=model_name, tool_name=tool_name, serializable_kwargs=serializable_kwargs)

        if key not in self._calls:
            self._calls[key] = 1
            return 1

        self._calls[key] += 1
        return self._calls[key]


async def get_models_available_to_user(user_id: int, image_generation: bool = False) -> list[ModelChangeSchema]:
    """List the models available to a user for the delegate tool.

    A model-listing outage must never break the delegate flow, so an
    unavailable listing degrades to an empty result with a warning instead of
    propagating the failure.

    Args:
        user_id: The user identifier used to fetch the model listing.
        image_generation: Whether to list image-generation models.

    Returns:
        The available models, or an empty list when the listing is unavailable.
    """
    from chibi.services.user import get_models_available

    try:
        data: list[ModelChangeSchema] = await get_models_available(user_id=user_id, image_generation=image_generation)
    except ModelsUnavailableError as e:
        logger.warning(f"Model listing is unavailable for the delegate tool, returning an empty list: {e}")
        return []
    return data
