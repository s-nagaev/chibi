import asyncio
import json
import time
from pathlib import Path
from typing import Any

from loguru import logger
from telegram import (
    CallbackQuery,
)

from chibi.config import application_settings, gpt_settings
from chibi.interfaces.interface import UserInterface
from chibi.models import AttachmentMeta
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema, VisionResultSchema
from chibi.services.events.subagent_events import subagent_tracker
from chibi.services.providers import RegisteredProviders
from chibi.services.providers.tools import ToolResponseSchema
from chibi.services.providers.tools.media import ALLOWED_REFERENCE_MIME_TYPES, MAX_REFERENCE_IMAGE_BYTES
from chibi.services.providers.utils import get_usage_msg
from chibi.services.task_manager import task_manager
from chibi.services.usage_cache import UsageCacheStore
from chibi.services.user import (
    clone_thread_messages,
    delete_thread_from_map,
    delete_thread_lineage,
    describe_image,
    generate_image,
    get_chibi_user,
    get_llm_chat_completion_answer,
    get_models_available,
    get_thread_children,
    reset_chat_history,
    save_thread_name,
    set_active_model,
    set_api_key,
    user_has_reached_images_generation_limit,
)
from chibi.storage.files import FileStorage
from chibi.utils.ack_sentinel import is_pure_ack, strip_ack_sentinel
from chibi.utils.app import handle_gpt_exceptions
from chibi.utils.bot import indicator


@handle_gpt_exceptions
async def handle_model_selection(
    interface: UserInterface,
    model: ModelChangeSchema,
    query: CallbackQuery,
) -> None:
    await set_active_model(interface=interface, model=model)
    logger.info(f"{interface.user_data} switched to model '{model.name} ({model.provider})'")
    await query.edit_message_text(text=f"Selected model: '{model.name} ({model.provider})'")


@handle_gpt_exceptions
async def handle_tool_response(tool_response: ToolResponseSchema, interface: UserInterface) -> None:
    chat_response: ChatResponseSchema = await get_llm_chat_completion_answer(
        storage_id=interface.storage_id, tool_message=tool_response, interface=interface
    )
    usage_message = get_usage_msg(chat_response.usage)

    # Render-time suppression (task 5): a turn whose message(s) are hidden
    # (ack_silently) delivers nothing. The legacy pure-ACK marker check stays
    # as the fallback for historical marker bodies and backends that ignored
    # forcing. Both checks precede any interface send; nothing is dropped
    # from storage here: the hidden messages were already persisted.
    if chat_response.visibility == "hidden" or is_pure_ack(chat_response.answer):
        # Interfaces that buffer reasoning for later delivery (IDE stdio)
        # must absorb the hidden turn's private CoT so it can never ride a
        # later continuation frame. The getattr guard keeps non-UserInterface
        # test stubs working; every real interface inherits the no-op.
        absorb = getattr(interface, "absorb_hidden_turn_reasoning", None)
        if absorb is not None:
            await absorb()
        logger.info(
            f"[{interface.user_data}-{interface.chat_data}] LLM silently received tool result "
            f"(answer: {chat_response.answer}). No user notification required. {usage_message}"
        )
        return None

    if application_settings.log_prompt_data:
        answer_to_log = chat_response.answer.replace("\r", " ").replace("\n", " ")
        logged_answer = f"Answer: {answer_to_log}"
    else:
        logged_answer = ""

    logger.info(
        f"{interface.user_data} got {chat_response.provider} ({chat_response.model}) answer in "
        f"the {interface.chat_data}. {logged_answer} {usage_message}"
    )
    await interface.send_tool_answer(
        content=strip_ack_sentinel(chat_response.answer),
        model=chat_response.model,
        provider=chat_response.provider,
    )


async def handle_scheduler_trigger(trigger_text: str, job_id: str, interface: UserInterface) -> None:
    """Wake the agent with a scheduler trigger and deliver or suppress its answer.

    The trigger goes through the same LLM chain as user turns (with the
    third-type "scheduled_trigger" prompt and the "not a user" guardrail).
    If the agent answers with a pure ACK marker, nothing is delivered to the
    user; otherwise the answer is sent to the chat/thread fixed in the job
    context via the provided interface.

    Args:
        trigger_text: Trigger text from the fired scheduler job payload.
        job_id: Identifier of the scheduler job that fired.
        interface: Interface bound to the job's chat/thread context (e.g.
            SchedulerInterface).

    Raises:
        GptException: If the LLM chain fails with a provider error. The
            exception propagates to the caller on purpose: the agent job
            dispatcher owns scheduler failure reporting and
            applies the anti-flood notification policy itself, so provider
            errors must not be swallowed here.
    """
    time_start = time.time()
    logger.bind(user_id=interface.user_id).info(
        f"{interface.user_data} scheduler trigger fired (job '{job_id}') in the {interface.chat_data}"
        f"{': ' + trigger_text if application_settings.log_prompt_data else ''}"
    )

    async with indicator(coro_func=interface.send_action_typing):
        chat_response: ChatResponseSchema = await get_llm_chat_completion_answer(
            storage_id=interface.storage_id,
            interface=interface,
            scheduler_trigger_text=trigger_text,
            scheduler_job_id=job_id,
        )
    usage_message = get_usage_msg(chat_response.usage)

    if application_settings.log_prompt_data:
        answer_to_log = chat_response.answer.replace("\r", " ").replace("\n", " ")
        logged_answer = f"Answer: {answer_to_log}"
    else:
        logged_answer = ""

    # Render-time suppression (task 5), same rule as handle_tool_response.
    if chat_response.visibility == "hidden" or is_pure_ack(chat_response.answer):
        absorb = getattr(interface, "absorb_hidden_turn_reasoning", None)
        if absorb is not None:
            await absorb()
        logger.bind(user_id=interface.user_id).info(
            f"[{interface.user_data}-{interface.chat_data}] LLM silently acknowledged scheduler trigger "
            f"'{job_id}' (answer: {chat_response.answer}). No user notification required. {usage_message}"
        )
        return None

    completion_time = time.time() - time_start
    logger.bind(user_id=interface.user_id).info(
        f"{interface.user_data} got {chat_response.provider} ({chat_response.model}) answer for the scheduler "
        f"trigger '{job_id}' in the {interface.chat_data}. {logged_answer} {usage_message} "
        f"[{'%.2f' % completion_time}s]"
    )
    await interface.send_message(message=strip_ack_sentinel(chat_response.answer))
    return None


@handle_gpt_exceptions
async def handle_user_prompt(interface: UserInterface) -> None:
    time_start = time.time()
    text_prompt = await interface.get_text_prompt()
    voice_prompt = await interface.get_voice_prompt()
    caption_prompt = await interface.get_caption()
    replied_to_prompt = await interface.get_replied_to_prompt()

    if text_prompt and text_prompt.startswith("/ask"):
        text_prompt = text_prompt.replace("/ask", "", 1).strip()

    if text_prompt:
        prompt_to_log = text_prompt.replace("\r", " ").replace("\n", " ")
    elif caption_prompt:
        prompt_to_log = caption_prompt.replace("\r", " ").replace("\n", " ")
    else:
        prompt_to_log = "voice message"

    logger.info(
        f"{interface.user_data} sent a new message in the {interface.chat_data}"
        f"{': ' + prompt_to_log if application_settings.log_prompt_data else ''}"
    )

    if replied_to_prompt and application_settings.log_prompt_data:
        replied_to_log = replied_to_prompt.replace("\r", " ").replace("\n", " ")
        logger.info(f"{interface.user_data} replied to a message: {replied_to_log}")

    async with indicator(coro_func=interface.send_action_typing):
        chat_response: ChatResponseSchema = await get_llm_chat_completion_answer(
            storage_id=interface.storage_id,
            user_text_message=text_prompt,
            user_voice_message=voice_prompt,
            user_caption=caption_prompt,
            replied_to_message=replied_to_prompt,
            interface=interface,
        )

    setattr(interface, "response_model", chat_response.model)
    setattr(interface, "response_provider", chat_response.provider)
    # Carry the provider-reported usage of this request so transports that
    # build result frames (IDE stdio) can expose real token counts. Interfaces
    # without the attribute simply ignore it.
    if chat_response.usage is not None:
        setattr(interface, "response_usage", chat_response.usage)
    usage = chat_response.usage
    usage_message = get_usage_msg(usage)

    if application_settings.log_prompt_data:
        answer_to_log = chat_response.answer.replace("\r", " ").replace("\n", " ")
        logged_answer = f"Answer: {answer_to_log}"
    else:
        logged_answer = ""

    # Carry the turn's visibility so transports that build result frames
    # (IDE stdio) can suppress private-CoT thoughts on a hidden turn.
    # Interfaces without the attribute simply ignore it.
    setattr(interface, "response_visibility", chat_response.visibility)

    # Render-time suppression (task 5), same rule as handle_tool_response.
    # The 👌 reaction still fires: the user is shown the request was received,
    # only the content is withheld.
    if chat_response.visibility == "hidden" or is_pure_ack(chat_response.answer):
        logger.info(
            f"[{interface.user_data}-{interface.chat_data}] LLM silently received user request "
            f"(answer: {chat_response.answer}). No user notification required. {usage_message}"
        )
        try:
            await interface.send_reaction(reaction="👌")
        except Exception as e:
            logger.error(f"{interface.user_data}: Couldn't set message reaction due to exception: {e}")
        return None
    time_end = time.time()
    completion_time = time_end - time_start
    logger.info(
        f"{interface.user_data} got {chat_response.provider} ({chat_response.model}) answer in "
        f"the {interface.chat_data}. {logged_answer} {usage_message} [{'%.2f' % completion_time}s]"
    )
    await interface.send_message(message=strip_ack_sentinel(chat_response.answer))
    return None


async def handle_reset(interface: UserInterface) -> None:
    logger.info(f"{interface.user_data}: conversation history reset.")

    await reset_chat_history(storage_id=interface.storage_id, thread_id=interface.thread_id)
    # The cached prompt size reflects the pre-reset history and would
    # misreport the context size on the next turn.
    UsageCacheStore().invalidate(user_id=interface.storage_id, thread_id=interface.thread_id)
    task_manager.kill_all_user_tasks(user_id=interface.storage_id, thread_id=interface.thread_id)
    # Placed after the kill sequence on purpose: the flush reflects the
    # authoritative post-kill state, and retiring the counters here turns
    # the cleanup-path events of individually killed subagents into no-ops.
    subagent_tracker.kill_flush(interface.thread_id)
    await interface.send_message(message="Done!", reply=False)


async def handle_stop(interface: UserInterface) -> None:
    logger.info(f"{interface.user_data}: stopping everything...")

    task_manager.kill_all_user_tasks(user_id=interface.storage_id, thread_id=interface.thread_id)
    # Same placement rationale as in handle_reset.
    subagent_tracker.kill_flush(interface.thread_id)
    await interface.send_message(message="Everything stopped.", reply=False)


@handle_gpt_exceptions
async def handle_image_generation(prompt: str, interface: UserInterface) -> None:
    if await user_has_reached_images_generation_limit(user_id=interface.user_id):
        await interface.send_message(
            message=(
                f"Sorry, you have reached your monthly images generation limit "
                f"({gpt_settings.image_generations_monthly_limit}). Please, try again later."
            )
        )
        return None

    logger.info(
        f"{interface.user_data} sent image generation request in the {interface.chat_data}"
        f"{': ' + prompt if application_settings.log_prompt_data else ''}"
    )

    # The user finds it psychologically easier to wait for a response from the chatbot when they see its activity
    # during the entire waiting time.
    async with indicator(coro_func=interface.send_action_uploading_photo):
        image_data = await generate_image(interface=interface, prompt=prompt)
        await interface.send_images(images=image_data)

    log_message = f"{interface.user_data} got a successfully generated image(s)"
    if application_settings.log_prompt_data and isinstance(image_data[0], str):
        log_message += f": {image_data}"
    logger.info(log_message)
    return None


async def handle_provider_api_key_set(provider_name: str, interface: UserInterface) -> None:
    logger.info(f"{interface.user_data} provides API Key for provider '{provider_name}'.")

    api_key = await interface.get_text_prompt()
    if not api_key:
        return None

    api_key = api_key.strip()

    provider = RegisteredProviders.get_class(provider_name)
    if not provider:
        return None

    if not await provider(token=api_key).api_key_is_valid():
        await interface.send_message(message="Sorry, but API key you have provided does not seem correct.")
        logger.warning(f"{interface.user_data} provided invalid key.")
        return None

    await set_api_key(user_id=interface.user_id, api_key=api_key, provider_name=provider_name)
    RegisteredProviders.register_as_available(provider=provider)

    await interface.send_message(
        message=(
            f"Your {provider_name} API Key successfully set! 🦾\n\nNow you may check available models in /llm_models."
        )
    )
    await interface.delete_last_user_message()
    logger.info(f"{interface.user_data} successfully set up {provider_name} Key.")


@handle_gpt_exceptions
async def handle_available_model_options(
    user_id: int,
    interface: UserInterface,
    image_generation: bool = False,
) -> list[ModelChangeSchema]:
    return await get_models_available(user_id=user_id, image_generation=image_generation, thread_id=interface.thread_id)


async def handle_image_understanding(
    interface: UserInterface,
    storage: FileStorage,
    file_id: str,
    mime_type: str,
) -> VisionResultSchema:
    file_bytes = await storage.get_bytes(file_id=file_id)
    return await describe_image(user_id=interface.user_id, image=file_bytes, mime_type=mime_type)


def _vision_eligible_upload(meta: AttachmentMeta) -> bool:
    """Report whether an upload qualifies for the describe-then-reference vision path.

    Mirrors the Telegram photo branch: only images whose MIME type the vision
    providers accept and whose size fits the reference-image cap are described.
    Larger images (the desktop stores a downscaled describe-copy for them) and
    unsupported formats stay plain attachments without vision. The media.py
    caps are consumed as-is and never modified here.

    Args:
        meta: Validated upload metadata.

    Returns:
        True when the upload should be described by the vision provider.
    """
    return (
        meta.kind == "image"
        and meta.mime_type in ALLOWED_REFERENCE_MIME_TYPES
        and meta.size <= MAX_REFERENCE_IMAGE_BYTES
    )


async def _describe_upload_entry(meta: AttachmentMeta, user_id: int) -> dict[str, Any]:
    """Describe one vision-eligible upload, degrading silently on failure.

    Args:
        meta: Validated upload metadata pointing at the stored image file.
        user_id: Storage identity whose vision provider describes the image.

    Returns:
        A caption entry carrying the storage path (the path-based
        tool-reference surface for ``analyze_image`` / ``generate_image``)
        and the short description, or a ``None`` description when the
        describe call failed for any reason.
    """
    entry: dict[str, Any] = {"filename": meta.filename, "path": meta.path, "short_description": None}
    try:
        image_path = Path(meta.path)
        # The backend is the source of truth: the metadata was validated at
        # receipt, but the vision decision is re-checked against the file on
        # disk right before the side-call.
        if image_path.stat().st_size > MAX_REFERENCE_IMAGE_BYTES:
            logger.warning(
                "Skipping vision for upload '{}': file on disk exceeds the reference image cap",
                meta.filename,
            )
            return entry
        vision_result = await describe_image(
            user_id=user_id,
            image=image_path.read_bytes(),
            mime_type=meta.mime_type,
        )
        entry["short_description"] = vision_result.short_description
    except Exception:
        # Silent degradation, mirroring the Telegram photo branch but fixing
        # its failure mode: the upload is never dropped and never fails the
        # turn. It attaches with no description and the agent can still
        # analyze the file by path through its own tools.
        logger.exception("Image understanding failed for upload '{}'; attaching without a description", meta.filename)
    return entry


async def handle_upload_vision(
    interface: UserInterface,
    attachments: list[AttachmentMeta],
    prompt: str | None = None,
) -> None:
    """Run describe-then-reference vision for a desktop request's image uploads.

    Mirrors the Telegram photo upload branch: every vision-eligible image is
    described by the user's vision provider in a side-call (the bytes are read
    from the validated attachment storage by path, never from a file-id
    storage), and the caption JSON is staged on the interface, where
    ``handle_user_prompt`` picks it up and the prompt builder turns it into a
    plain-text ``role="user"`` message. The caption is the vision-specific
    addition on top of the structured ``attachments`` block: both surfaces
    coexist for a described image, and the storage path in both keeps the
    tool references path-based.

    Silent describe failures degrade to an attached-but-undescribed entry;
    the caption is still staged, so an image-only request never turns into a
    "no prompt data" failure.

    Args:
        interface: The request's user interface receiving the staged caption.
        attachments: The request's validated upload metadata.
        prompt: The typed prompt traveling with the uploads, if any.
    """
    eligible = [meta for meta in attachments if _vision_eligible_upload(meta)]
    if not eligible:
        return None
    entries = list(await asyncio.gather(*(_describe_upload_entry(meta, interface.user_id) for meta in eligible)))
    caption = {
        "user_caption": prompt or "no data",
        "images": entries,
    }
    interface.set_caption(json.dumps(caption))


async def handle_new_thread(interface: UserInterface, args: list[str] | None = None) -> None:
    """Handle /new_thread command: create a Telegram forum thread and register it for the user.

    Args:
        interface: The user interface instance.
        args: Optional list of arguments for the thread name.

    Raises:
        Exception: If an error occurs during thread creation.
    """

    try:
        name = " ".join(args).strip() if args else ""
        new_thread_id = await interface.create_thread(name=name)
        if new_thread_id == -1:
            await interface.send_message(
                message="❌ Failed to create thread. Make sure the bot has the required permissions."
            )
            return None

        await save_thread_name(storage_id=interface.storage_id, thread_id=new_thread_id, name=name)
        await interface.send_message(message=f"✅ Thread created: {name} (ID: {new_thread_id})")
    except Exception as e:
        logger.error(f"{interface.user_data}: Error in /new_thread: {e}")
        await interface.send_message(message="❌ An error occurred while creating the thread. Please try again later.")


async def handle_clone_thread(interface: UserInterface, args: list[str] | None = None) -> None:
    """Handle /clone_thread command: clone current thread messages and preferences to a new thread.

    Args:
        interface: The user interface instance.
        args: Optional list of arguments for the cloned thread name.
    """
    user = await get_chibi_user(user_id=interface.storage_id)
    name = " ".join(args).strip() if args else None

    if not name:
        n = len(user.thread_messages_map) + 1
        name = f"Thread {n}"

    new_thread_id = await interface.create_thread(name=name)
    if new_thread_id == -1:
        await interface.send_message(
            message="❌ Failed to create thread. Make sure the bot has the required permissions."
        )
        return None

    cloned_messages = await clone_thread_messages(
        storage_id=interface.storage_id, old_thread_id=interface.thread_id, new_thread_id=new_thread_id
    )
    # The clone produces a thread whose conversation is a copy of the
    # source's: any cached prompt size for the destination key must not
    # survive (a fresh destination has no cache entry, but the helper is
    # the single invalidation entry point for every history-forking path
    # and is a no-op when nothing is cached).
    UsageCacheStore().invalidate(user_id=interface.storage_id, thread_id=new_thread_id)
    message = f"✅ Thread cloned: {name} (ID: {new_thread_id}). {cloned_messages} messages copied."

    await interface.send_message(message=message)
    await interface.send_message(message=message, thread_id=new_thread_id)
    return None


async def handle_drop_thread(interface: UserInterface, args: list[str] | None = None) -> None:
    """Handle /drop_thread command: permanently delete the current thread and all its messages.

    Args:
        interface: The user interface instance.
        args: Optional list of arguments (e.g. for confirmation).
    """

    if interface.thread_id == 0:
        await interface.send_message(message="❌ Cannot delete the default thread.")
        return None

    if not args or "confirm" not in args:
        message = "⚠️ This will permanently delete this thread and all its messages. "
        children = await get_thread_children(storage_id=interface.storage_id, thread_id=interface.thread_id)
        if children:
            message += (
                f"This thread has {len(children)} fork(s) created from it. After deletion, "
                "those forks' ancestor memory search may still surface this thread's archived "
                "messages for up to 180 days, until automatic pruning removes them. "
            )
        message += "Type `/drop_thread confirm` to proceed."
        await interface.send_message(message=message)
        return None

    children = await get_thread_children(storage_id=interface.storage_id, thread_id=interface.thread_id)
    if children:
        await interface.send_message(
            message=f"⚠️ This thread has {len(children)} fork(s) created from it. After deletion, "
            "their ancestor memory search may still surface this thread's archived messages "
            "for up to 180 days, until automatic pruning removes them."
        )
    success = await interface.delete_thread()
    if not success:
        await interface.send_message(
            message="❌ Failed to delete thread. Make sure the bot has the required permissions."
        )
        return None

    await reset_chat_history(storage_id=interface.storage_id, thread_id=interface.thread_id)
    UsageCacheStore().invalidate(user_id=interface.storage_id, thread_id=interface.thread_id)
    await delete_thread_from_map(storage_id=interface.storage_id, thread_id=interface.thread_id)
    await delete_thread_lineage(storage_id=interface.storage_id, thread_id=interface.thread_id)
    return None
