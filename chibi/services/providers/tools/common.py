import asyncio
import time
from collections.abc import Coroutine
from typing import Any, Unpack, cast
from uuid import uuid4

from loguru import logger
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import gpt_settings
from chibi.interfaces.attachment_delivery import attachment_frame_payload
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema
from chibi.services.events.subagent_events import subagent_tracker
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.tool import ChibiTool
from chibi.services.providers.tools.utils import (
    AdditionalOptions,
    get_models_available_to_user,
    get_sub_agent_response,
    resolve_session_context,
)
from chibi.services.subagent_registry import SubagentRecord, SubagentRegistry, make_prompt_preview
from chibi.utils.app import convert_list_of_models_to_str
from chibi.utils.dates import now_local


class GetAvailableLLMModelsTool(ChibiTool):
    register = False
    loop_warning: int = 10
    loop_break: int = 12
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="get_available_llm_models",
            description="Get LLM models and providers available for user.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    )
    name = "get_available_llm_models"

    @classmethod
    async def function(cls, **kwargs: Unpack[AdditionalOptions]) -> dict[str, Any]:
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ToolException("This function requires user_id to be automatically provided.")

        logger.log("TOOL", f"Getting available LLM models for user {user_id}...")

        data: list[ModelChangeSchema] = await get_models_available_to_user(user_id=user_id, image_generation=False)

        return {
            "available_models": convert_list_of_models_to_str(models=data),
        }


class DelegateTool(ChibiTool):
    register = gpt_settings.allow_delegation
    run_in_background_by_default = True
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="delegate_task",
            description=(
                "Delegate exactly one task to a sub-agent - an LLM identical to you. The prompt should be "
                "exhaustive and expect a concrete result, or an explanation for its absence. The task should be "
                "as atomic as possible. Delegate preferably tasks that involve processing large volumes of "
                "information, to avoid saturating your context. Try to assign simpler tasks to cheaper and faster "
                "models."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Prompt"},
                    "provider_and_model": {
                        "type": "string",
                        "description": (
                            "Provider and model as a single 'provider/model_name' string, "
                            "case-insensitive, split on the first '/'. Usage examples: "
                            'provider_and_model="Melious/glm-5.3-flash"; '
                            'provider_and_model="OpenAI/gpt-6-luna"; '
                            'provider_and_model="Gemini/models/gemini-3.8-flash". '
                            "The legacy provider_name and model_name fields are not accepted anymore."
                        ),
                    },
                    "subagent_name": {
                        "type": "string",
                        "description": (
                            "Optional short human-readable name of the subagent shown in the UI (max 80 characters)"
                        ),
                    },
                    "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 0},
                },
                "required": ["prompt"],
            },
        ),
    )
    name = "delegate_task"

    @classmethod
    async def function(
        cls,
        prompt: str,
        provider_and_model: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        subagent_name: str | None = None,
        timeout: float | None = gpt_settings.delegate_task_timeout,
        **kwargs: Unpack[AdditionalOptions],
    ) -> dict[str, Any]:
        """Delegate one task to a sub-agent running a chosen provider/model.

        The model target is selected exclusively through ``provider_and_model``
        ("provider/model_name", case-insensitive, split on the first "/").
        Usage examples: provider_and_model="Melious/glm-5.3-flash",
        provider_and_model="OpenAI/gpt-6-luna",
        provider_and_model="Gemini/models/gemini-3.8-flash".
        """
        user_id = kwargs.get("user_id")
        if not user_id:
            raise ToolException("This function requires user_id to be automatically provided.")

        caller_model = kwargs.get("caller_model", "unknown model")
        caller_provider = kwargs["caller_provider"]

        if provider_name or model_name:
            # The legacy pair is removed from the schema on purpose: an
            # explicit rejection keeps hallucinated legacy calls visible
            # instead of silently redirecting them to the merged parameter.
            raise ToolException(
                "provider_name and model_name are no longer supported. Use the single "
                "provider_and_model parameter in 'provider/model_name' format, "
                "i.e. 'OpenAI/gpt-5.2'."
            )

        if provider_and_model:
            available_models: list[ModelChangeSchema] = await get_models_available_to_user(user_id=user_id)
            if not available_models:
                # An empty list means every provider key is missing or invalid,
                # so no session for the user could even exist in practice. The
                # fix belongs to the user's configuration, not to the model.
                raise ToolException(
                    "No models are currently available for delegation. Ask the user to check "
                    "that at least one provider API key is configured and valid."
                )
            combos = ", ".join(f"{model.provider}/{model.name}" for model in available_models)

            raw = provider_and_model.strip()
            provider_raw, sep, model_raw = raw.partition("/")
            if not sep or not provider_raw.strip() or not model_raw.strip():
                raise ToolException(
                    "provider_and_model must be in 'provider/model_name' format, i.e. 'OpenAI/gpt-5.2'. "
                    f"Available combinations: {combos}"
                )
            target_provider = provider_raw.strip()
            target_model = model_raw.strip()

            matches = [
                model
                for model in available_models
                if model.provider.casefold() == target_provider.casefold()
                and model.name.casefold() == target_model.casefold()
            ]
            if not matches:
                raise ToolException(
                    "Unknown provider/model combination. Matching is case-insensitive. "
                    f"Available combinations: {combos}"
                )
            provider_name = matches[0].provider
            model_name = matches[0].name
        else:
            provider_name = caller_provider
            model_name = caller_model

        logger.log("DELEGATE", f"[{caller_model}] Delegating a task to {model_name}: {prompt}")

        caller_storage_id, caller_thread_id = resolve_session_context(**kwargs)

        # A fresh identifier per subagent instance: the IDE client keys its
        # subagent rows by it, so two concurrent subagents sharing the same
        # model label stay distinguishable. It travels on both the started and
        # the finished event of this delegation, and the interface hands it to
        # every tool payload the subagent issues so its tool_event frames are
        # attributed to this instance.
        subagent_id = uuid4().hex
        subagent_interface = SubagentInterface(
            user_id=user_id,
            storage_id=caller_storage_id,
            thread_id=caller_thread_id,
            subagent_id=subagent_id,
        )
        coro = get_sub_agent_response(
            user_id=user_id,
            prompt=prompt,
            provider_name=provider_name,
            model_name=model_name,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            tool_interface=subagent_interface,
        )
        # Every validation failure above raised before this line, so a
        # failed delegation attempt (bad tool params and the like) is never
        # counted and never emits a started event. The matching finally
        # below guarantees the finished event on every exit path, including
        # the timeout and cancellation branches.
        subagent_tracker.subagent_started(caller_thread_id, name=model_name, subagent_id=subagent_id)
        try:
            # A dedicated inner task makes the cancellable handle of this
            # delegation precise at every nesting depth: a nested delegation
            # runs in the foreground inside the child subagent's own task, so
            # asyncio.current_task() there points at the ancestor and killing
            # it would cancel the whole child. Cancelling `inner` hits exactly
            # this delegation; outer cancellation (e.g. /stop) still
            # propagates through wait_for below, so its semantics are
            # unchanged.
            inner: asyncio.Task[ChatResponseSchema] = asyncio.create_task(
                # inject_database types the wrapper as returning Awaitable, but
                # at runtime calling it produces a coroutine object.
                cast("Coroutine[Any, Any, ChatResponseSchema]", coro),
                name=f"subagent-{subagent_id}",
            )
            # Contiguity invariant: create_task -> register -> await stay
            # three contiguous synchronous statements with no awaits between
            # them, so a cancellation can never land between task creation
            # and registration. The registry is the shared mutable state
            # sanctioned for the subagent-control feature (AGENTS.md §5.2
            # declared scope); register here and the tolerant unregister in
            # the finally below are its documented state changes.
            SubagentRegistry().register(
                SubagentRecord(
                    subagent_id=subagent_id,
                    user_id=user_id,
                    storage_id=caller_storage_id,
                    thread_id=caller_thread_id,
                    provider_name=provider_name,
                    model_name=model_name,
                    subagent_name=subagent_name or "",
                    prompt_preview=make_prompt_preview(prompt),
                    task=inner,
                    started_at=time.time(),
                )
            )
            response: ChatResponseSchema = await asyncio.wait_for(fut=inner, timeout=timeout)
        except asyncio.TimeoutError:
            raise ToolException("Timed out waiting for delegated task to complete!")
        finally:
            # Tolerant by design: the record is already gone when this
            # delegation was killed, because the killer unregisters first.
            SubagentRegistry().unregister(subagent_id)
            subagent_tracker.subagent_finished(caller_thread_id, name=model_name, subagent_id=subagent_id)

        logger.log("SUBAGENT", f"[{model_name or caller_model}] Delegated task is done: {response.answer}")

        # Loud-empty delegation contract (ruling D1). Terminal interception in
        # the agent loops is by tool-name membership and never consults the
        # offered list (terminal_calls.is_terminal_call), so an interface-less
        # sub-agent that hallucinates ack_silently() still ends its turn with
        # an empty answer. An empty delegation result must therefore never
        # reach the parent as a success: {"response": ""} is indistinguishable
        # from a swallowed report. Raising ToolException here turns the empty
        # answer into an error tool result for the parent; both the foreground
        # call and the background resumption path funnel through this function,
        # so one rule covers both. No tool result is ever created for the
        # terminal call itself — the loudness lives only at this boundary.
        if not response.answer.strip():
            raise ToolException(
                "The delegated sub-agent returned an EMPTY report: its turn ended without any text "
                "(it may have ended silently or produced no output). Treat this as a failed "
                "delegation: re-run it with a refined instruction or handle the task yourself."
            )

        # Media the sub-agent produced is reported back explicitly: the
        # detached interface persists it under the parent's own media
        # directory and records the metadata here, so the parent sees the
        # files even when the sub-agent's text report omits their paths. The
        # parent already owns send_image/send_audio/send_video and can
        # deliver them to the user itself.
        result: dict[str, Any] = {"response": response.answer}
        attachments = [attachment_frame_payload(meta) for meta in subagent_interface.media_attachments]
        if attachments:
            result["attachments"] = attachments
        return result


class GetCurrentDatetimeTool(ChibiTool):
    register = True
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="get_current_datetime",
            description="Get the current date and time.",
            parameters={"type": "object", "properties": {}, "required": []},
        ),
    )
    name = "get_current_datetime"

    @classmethod
    async def function(cls, **kwargs: Unpack[AdditionalOptions]) -> dict[str, str]:
        logger.log("TOOL", f"[{kwargs.get('caller_model', 'unknown model')}] Getting current date & time")
        now = now_local()
        return {
            "datetime_now": now.strftime("%Y-%m-%d %H:%M:%S %Z%z"),
        }


class SayTool(ChibiTool):
    """Terminal delivery tool: the only channel for user-facing communication.

    Never dispatched as an ordinary tool: the agent loop must intercept a
    ``say()`` call, persist ``text`` as the visible assistant message and end
    the turn without producing a tool result (sub-task 4b). Until that branch
    lands, the base-class dispatch path would treat this call like any other
    tool, which is the acknowledged intermediate state of sub-task 4a.
    """

    register = True
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="say",
            description=(
                "Deliver a message to the user. This is the ONLY channel for user-facing "
                "communication: text written outside this tool is never shown to the user. "
                "Call say() whenever the user is owed an answer or anything worth reporting. "
                "Calling say() ENDS your turn — it must be the last call of the turn."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The message the user will see.",
                    },
                },
                "required": ["text"],
            },
        ),
    )
    name = "say"


class AckSilentlyTool(ChibiTool):
    """Terminal service acknowledgement: ends the turn with nothing delivered.

    The user never sees this response; it is not a quiet version of ``say()``.
    Never dispatched as an ordinary tool: the agent loop must intercept an
    ``ack_silently()`` call, persist a hidden assistant message and end the
    turn without producing a tool result (sub-task 4b). Until that branch
    lands, the base-class dispatch path would treat this call like any other
    tool, which is the acknowledged intermediate state of sub-task 4a.
    """

    register = True
    run_in_background_by_default = False
    allow_model_to_change_background_mode = False
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="ack_silently",
            description=(
                "Silently absorb a background event (a tool or scheduler result) and end the "
                "turn with NOTHING delivered to the user. This is a service response: the user "
                "NEVER sees it, and it is not a quiet version of say(). Admission rule: "
                "ack_silently() is accepted only when an answer is no longer owed for this user "
                "turn — the user already has the substance (a full answer was delivered) or more "
                "background work is still running. It is REFUSED when the tool response you are "
                "absorbing carries the only answer of the turn, or when nothing was ever "
                "delivered: say() the answer instead. Calling ack_silently() ENDS your turn — it "
                "must be the last call of the turn."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    )
    name = "ack_silently"
