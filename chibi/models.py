import asyncio
import base64
import binascii
import itertools
import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional, cast

from anthropic.types import (
    AssistantMessageParam,
    MessageParam,
    TextBlockParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    UserMessageParam,
)
from google.genai.types import ContentDict, FunctionCallDict, PartDict
from loguru import logger
from mistralai.client.models import (
    AssistantMessage as MistralAssistantMessage,
)
from mistralai.client.models import (
    FunctionCall as MistralFunctionCall,
)
from mistralai.client.models import (
    SystemMessage as MistralSystemMessage,
)
from mistralai.client.models import (
    TextChunk as MistralTextChunk,
)
from mistralai.client.models import (
    ToolCall as MistralToolCall,
)
from mistralai.client.models import (
    ToolMessage as MistralToolMessage,
)
from mistralai.client.models import (
    UserMessage as MistralUserMessage,
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from pydantic import BaseModel, Field, field_serializer, field_validator

from chibi.config import application_settings, gpt_settings
from chibi.exceptions import (
    NoProviderSelectedError,
)
from chibi.schemas.app import ModelChangeSchema

if TYPE_CHECKING:
    from chibi.services.providers import RegisteredProviders
    from chibi.services.providers.provider import Provider

MODELS_CACHE_TTL_SECONDS = 60 * 60
MODELS_FAILURE_COOLDOWN_SECONDS = 45
# Per-provider cap on one model-enumeration await: a dead or slow provider
# must not stall the whole listing gather.
MODELS_DISCOVERY_TIMEOUT_SECONDS = 10

# Cache key for the user-level model listing: (user id, image flag, video
# flag). The key is stable per user id, so two User instances built for the
# same account share one cache entry instead of fragmenting it per object
# repr. The dicts holding these keys live on the User class and are used
# exclusively by User.get_available_models, which is why the method name is
# not part of the key.
ModelsCacheKey = tuple[int, bool, bool]


class ModelsUnavailableError(Exception):
    """Every provider failed to enumerate its models and no cached listing exists."""


CHAT_COMPLETION_CLASSES = {
    "assistant": ChatCompletionAssistantMessageParam,
    "function": ChatCompletionFunctionMessageParam,
    "tool": ChatCompletionToolMessageParam,
    "user": ChatCompletionUserMessageParam,
}


def mistral_content_to_text(content: Any) -> str:
    """Flatten a Mistral message or delta content value into plain text.

    The SDK types ``content`` as a string or as a list of content chunks, and
    reasoning-capable models answer with the list form. Only top-level
    ``TextChunk`` entries are body text: the ``TextChunk`` entries nested inside
    a ``ThinkChunk`` are reasoning, and folding them into the answer would leak
    private chain-of-thought to the user. Unset, empty and unexpected values
    flatten to an empty string, so callers never inspect the raw shape.

    Args:
        content: The raw ``content`` value of a Mistral message or delta.

    Returns:
        The concatenated body text, empty when the value carries none.
    """
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    return "".join(chunk.text for chunk in content if isinstance(chunk, MistralTextChunk))


class FunctionSchema(BaseModel):
    id: str | None = None
    name: str
    arguments: str | None = None


class ToolSchema(BaseModel):
    id: str
    type: str = "function"
    function: FunctionSchema
    thought_signature: bytes | None = None

    @field_validator("thought_signature", mode="before")
    @classmethod
    def decode_signature_from_base64(cls, v: bytes | str | None) -> bytes | None:
        if v is None:
            return None

        if isinstance(v, bytes):
            return v

        if isinstance(v, str):
            try:
                return base64.b64decode(v)
            except binascii.Error:
                raise ValueError("Invalid base64 string for thought_signature")

        raise TypeError("thought_signature must be bytes or a base64 encoded string")

    @field_serializer("thought_signature")
    def serialize_signature_to_base64(self, value: bytes | None) -> str | None:
        if not value:
            return None
        return base64.b64encode(value).decode("ascii")


MessageVisibility = Literal["visible", "hidden"]

AttachmentKind = Literal["image", "audio", "video", "file"]


class AttachmentMeta(BaseModel):
    """Metadata for a single media attachment carried by a message.

    The file itself lives in the backend attachment storage; instances hold
    only where the bytes are and how the client should present them. The
    metadata never reaches an LLM payload: ``to_openai`` strips it together
    with the other transport-only fields, and the Anthropic/Google/Mistral
    converters build their payloads explicitly without it.
    """

    path: str = Field(description="Absolute path of the attachment file inside the backend attachment storage.")
    filename: str = Field(description="Original client-supplied filename, sanitized. Kept as metadata only.")
    mime_type: str = Field(description="MIME type of the attachment.")
    size: int = Field(description="Attachment file size in bytes.")
    kind: AttachmentKind = Field(description="Presentation kind: image, audio, video or file.")


# Marker written into ``Message.source`` for every message a compaction
# writes as the new thread history (the emergency seed and the tool-side
# seed alike). It is the only idempotency the seed needs: a repeated
# compaction recognises its own seed and REPLACES the thread through
# :func:`chibi.services.user.replace_thread_history` instead of appending
# to it. Lives beside ``Message`` (not in chibi.services.user) so the
# Chroma archival wrapper can read it without importing the service layer.
COMPACTION_SEED_SOURCE = "compaction_seed"

# Marker written into ``Message.source`` for every message a thread clone
# writes into the destination thread. A fork reaches its parent's history
# through the lineage recorded in ``User.thread_forks`` instead of owning a
# copy of it, so its clones must not be archived: identical content in two
# collections would double every search hit and shadow genuine results. The
# Chroma archival wrapper reads this marker to skip the clone. Deliberately
# distinct from ``COMPACTION_SEED_SOURCE`` so a cloned thread is never
# mistaken for a compaction seed by the seed-only history check. Lives beside
# ``Message`` (not in chibi.services.user) so the archival wrapper can read it
# without importing the service layer.
THREAD_FORK_CLONE_SOURCE = "thread_fork_clone"


class Message(BaseModel):
    id: int = Field(default_factory=time.time_ns)
    role: str
    content: str
    expire_at: float | None = None
    tool_calls: list[ToolSchema] | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    source: str | None = None
    visibility: MessageVisibility = "visible"
    attachments: list[AttachmentMeta] | None = Field(
        default=None,
        description="Media attachment metadata for the message. Never included in provider payloads.",
    )

    @property
    def estimate_tokens(self) -> int:
        return (len(self.content) + len(self.role)) // 4

    def to_openai(self) -> ChatCompletionMessageParam:
        wrapper_class = CHAT_COMPLETION_CLASSES.get(self.role)
        if not wrapper_class:
            raise ValueError(f"Role {self.role} seems not supported yet")

        # visibility and attachments are platform metadata: they must never reach the API payload.
        open_ai_message = wrapper_class(**self.model_dump(exclude={"expire_at", "visibility", "attachments"}))
        return open_ai_message

    @classmethod
    def from_openai(cls, open_ai_message: ChatCompletionMessageParam) -> "Message":
        # if not open_ai_message.get("tool_calls"):
        #     open_ai_message["tool_calls"] = []
        msg = cls(**open_ai_message)
        msg.source = "openai"
        return msg

    def to_anthropic(self) -> MessageParam:
        if self.role == "tool" and self.tool_call_id:
            return UserMessageParam(
                role="user",
                content=[
                    ToolResultBlockParam(
                        tool_use_id=self.tool_call_id,
                        type="tool_result",
                        content=self.content,
                    )
                ],
            )
        if self.role == "user":
            return UserMessageParam(
                role="user",
                content=[
                    TextBlockParam(
                        type="text",
                        text=self.content,
                    )
                ],
            )

        assistant_content: list[TextBlockParam | ToolUseBlockParam] = [
            TextBlockParam(
                type="text",
                text=self.content or "No content",
            )
        ]
        if self.tool_calls:
            for tool in self.tool_calls:
                assistant_content.append(
                    ToolUseBlockParam(
                        type="tool_use",
                        id=tool.id,
                        name=tool.function.name,
                        input=json.loads(tool.function.arguments) if tool.function.arguments else {},
                    )
                )
        return AssistantMessageParam(
            role="assistant",
            content=assistant_content,
        )

    @classmethod
    def from_anthropic(cls, anthropic_message: MessageParam) -> "Message":
        message_content = anthropic_message["content"]
        role: Literal["user", "assistant", "tool", "system"] = anthropic_message["role"]
        tool_call_id: str | None = None
        content: str = ""
        tool_name: str | None = None
        tools: list[ToolSchema] = []

        if isinstance(message_content, str):
            return cls(role=role, content=message_content)

        for content_block in message_content:
            if isinstance(content_block, dict):
                # TextBlockParam
                if content_block["type"] == "text":
                    content = content_block.get("text", "No content")

                # ToolResultBlockParam
                if content_block["type"] == "tool_result":
                    role = "tool"
                    tool_call_id = content_block.get("tool_use_id")
                    content = cast(str, content_block["content"])
                    tool_name = cls._get_tool_name(tool_result=content)

                # ToolUseBlockParam
                if content_block["type"] == "tool_use":
                    function = FunctionSchema(
                        name=content_block["name"],
                        arguments=json.dumps(content_block["input"]),
                    )
                    tool_name = content_block["name"]
                    tool_call_id = content_block["id"]
                    tool = ToolSchema(id=content_block["id"], function=function)
                    tools.append(tool)
        return cls(
            role=role,
            content=content,
            tool_calls=tools or None,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            source="anthropic",
        )

    def to_google(self) -> ContentDict:
        """Convert a Chibi Message to a Google AI ContentDict."""

        # Google uses 'model' for the assistant's role
        google_role = "model" if self.role == "assistant" else "user"

        # Handle tool calls from the assistant
        if self.role == "assistant" and self.tool_calls:
            parts: list[PartDict] = []
            # Add text content if present
            if self.content:
                parts.append({"text": self.content})
            # Add function calls
            for tool_call in self.tool_calls:
                args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
                parts.append(
                    PartDict(
                        function_call=FunctionCallDict(name=tool_call.function.name, args=args, id=tool_call.id),
                        thought_signature=tool_call.thought_signature,
                    )
                )

            return ContentDict(role=google_role, parts=parts)

        # tool_result_message
        if self.role == "tool" and self.tool_call_id:
            try:
                response_content = json.loads(self.content)
            except Exception:
                response_content = self.content

            return {
                "role": "user",
                "parts": [
                    {
                        "function_response": {
                            "id": self.tool_call_id,
                            "name": self.tool_name or self._get_tool_name(self.content),
                            "response": response_content,
                        }
                    }
                ],
            }

        # Handle simple text content for user or assistant
        if self.content:
            return {"role": google_role, "parts": [{"text": self.content}]}

        # Return empty content if no other case matches
        return {"role": google_role, "parts": []}

    @classmethod
    def from_google(cls, google_content: ContentDict | dict[str, Any]) -> "Message":
        """Convert a Google AI ContentDict to a Chibi Message."""

        # Map Google role back to Chibi role
        chibi_role = "assistant" if google_content.get("role") == "model" else google_content.get("role", "user")
        content = ""
        tools: list[ToolSchema] = []
        tool_call_id: str | None = None
        tool_name: str | None = None

        parts = google_content.get("parts") or []

        for part in parts:
            if isinstance(part, dict):
                # Text content
                if part.get("text"):
                    content = str(part["text"])

                # tool_call_message
                elif part.get("function_call"):
                    function_call = part["function_call"]
                    if function_call and isinstance(function_call, dict):
                        function = FunctionSchema(
                            name=function_call.get("name", ""),
                            arguments=json.dumps(function_call.get("args", {})),
                            id=function_call.get("id"),
                        )
                        # Generate a unique ID for the tool call
                        tool_id = function_call.get("id", f"call_{time.time_ns()}")
                        tool = ToolSchema(
                            id=tool_id, function=function, thought_signature=part.get("thought_signature")
                        )
                        tools.append(tool)

                # tool_result_message
                elif part.get("function_response"):
                    chibi_role = "tool"
                    function_response = part["function_response"]
                    if function_response and isinstance(function_response, dict):
                        tool_call_id = function_response.get("id")
                        content = json.dumps(function_response.get("response", {}))
                        tool_name = function_response.get("name", "")

        return cls(
            role=chibi_role,
            content=content,
            tool_calls=tools or None,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            source="google",
        )

    def to_mistral(self) -> MistralSystemMessage | MistralUserMessage | MistralAssistantMessage | MistralToolMessage:
        """Convert to MistralAI SDK format."""
        if self.role == "system":
            return MistralSystemMessage(content=self.content, role="system")

        elif self.role == "user":
            return MistralUserMessage(content=self.content, role="user")

        elif self.role == "assistant":
            mistral_tool_calls: list[MistralToolCall] | None = None
            if self.tool_calls:
                mistral_tool_calls = [
                    MistralToolCall(
                        id=tool.id,
                        function=MistralFunctionCall(
                            name=tool.function.name,
                            arguments=tool.function.arguments or "{}",
                        ),
                    )
                    for tool in self.tool_calls
                ]
            return MistralAssistantMessage(
                content=self.content,
                tool_calls=mistral_tool_calls,
                role="assistant",
            )

        elif self.role == "tool":
            return MistralToolMessage(
                content=self.content,
                tool_call_id=self.tool_call_id or "",
                name=None,
                role="tool",
            )

        # Fallback to user message
        return MistralUserMessage(content=self.content, role="user")

    def to_responses_items(self) -> list[dict]:
        """Convert Message to Responses API input items.

        Returns a list because assistant messages with tool_calls emit
        multiple items (message + function_call items).

        Returns:
            A list of dicts formatted for the OpenAI Responses API.
        """
        if self.role == "user":
            return [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": self.content}],
                }
            ]

        if self.role == "assistant":
            items: list[dict] = []
            # If there's text content, emit a message item first
            if self.content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": self.content}],
                    }
                )
            # Emit one function_call item per tool call
            if self.tool_calls:
                for tool in self.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tool.id,
                            "name": tool.function.name,
                            "arguments": tool.function.arguments or "{}",
                        }
                    )
            return items

        if self.role == "tool":
            return [
                {
                    "type": "function_call_output",
                    "call_id": self.tool_call_id or "",
                    "output": self.content,
                }
            ]

        # Fallback for unsupported roles
        return []

    @classmethod
    def from_mistral(
        cls,
        mistral_message: MistralUserMessage | MistralAssistantMessage | MistralToolMessage,
    ) -> "Message":
        """Convert from MistralAI SDK format to Chibi Message."""
        role: Literal["user", "assistant", "tool"] = mistral_message.role  # type: ignore

        # Extract content - handle different content types
        raw_content = mistral_message.content
        if isinstance(raw_content, str):
            content = raw_content
        elif raw_content is None:
            content = ""
        else:
            # Content is a list/complex type - convert to string
            content = str(raw_content)

        tool_calls: list[ToolSchema] | None = None
        tool_call_id: str | None = None

        if isinstance(mistral_message, MistralAssistantMessage) and mistral_message.tool_calls:
            tool_calls = [
                ToolSchema(
                    id=tool.id or "",
                    function=FunctionSchema(
                        name=tool.function.name,
                        arguments=tool.function.arguments,
                    ),
                )
                for tool in mistral_message.tool_calls
            ]

        if isinstance(mistral_message, MistralToolMessage):
            # Handle Unset/None/str types
            raw_tool_call_id = mistral_message.tool_call_id
            if raw_tool_call_id and not isinstance(raw_tool_call_id, type(None)):
                tool_call_id = str(raw_tool_call_id)

        return cls(
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            source="mistral",
        )

    @classmethod
    def _get_tool_name(cls, tool_result: str | dict[str, Any]) -> str | None:
        if isinstance(tool_result, dict):
            return tool_result.get("tool_name")
        try:
            tool_result_dict = json.loads(tool_result)
            return tool_result_dict.get("tool_name")
        except Exception as e:
            logger.warning(f"Could not parse tool name from tool result: {e}")
            return None


class ThreadUsageRecord(BaseModel):
    """Last provider-measured prompt size for one thread, with its provenance."""

    prompt_tokens: int = Field(description="Raw provider-reported prompt tokens of the measured request.")
    model: str = Field(description="Model name the measurement was taken on.")
    message_count: int = Field(description="Number of conversation messages included in the measured prompt.")
    measured_at: float = Field(default_factory=time.time, description="Unix timestamp of the measurement.")


class ThreadForkInfo(BaseModel):
    """Fork lineage record linking a thread to the parent thread it was forked from."""

    parent_thread_id: int = Field(description="ID of the thread this thread was forked from.")
    boundary_message_id: int = Field(
        description="Maximum original parent message ID visible to this fork at the moment of forking."
    )
    forked_at: float = Field(default_factory=time.time, description="Unix timestamp of the fork.")


class ImageMeta(BaseModel):
    id: int = Field(default_factory=time.time_ns)
    expire_at: float


class VideoMeta(BaseModel):
    """A single counted video generation with its monthly-expiry timestamp."""

    id: int = Field(default_factory=time.time_ns, description="Generation timestamp in nanoseconds, used as ID.")
    expire_at: float = Field(description="Unix timestamp when the generation stops counting toward the monthly limit.")


class TelegramFileMeta(BaseModel):
    file_id: str
    file_name: str
    file_size: int
    mime_type: str
    file_unique_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    short_description: str | None = None
    full_description: str | None = None
    text: str | None = None


class SelectedModel(BaseModel):
    name: str
    provider_name: str


class User(BaseModel):
    id: int
    alibaba_token: str | None = gpt_settings.alibaba_key
    anthropic_token: str | None = gpt_settings.anthropic_key
    deepseek_token: str | None = gpt_settings.deepseek_key
    gemini_token: str | None = gpt_settings.gemini_key
    mistralai_token: str | None = gpt_settings.mistralai_key
    openai_token: str | None = gpt_settings.openai_key
    tokens: dict[str, str] = {}
    messages: list[Message] = Field(default_factory=list)
    images: list[ImageMeta] = Field(default_factory=list)
    videos: list[VideoMeta] = Field(
        default_factory=list, description="Video generations counted toward the monthly limit."
    )
    selected_image_model_name: str | None = None  # TODO: Deprecated
    selected_image_provider_name: str | None = None  # TODO: Deprecated
    info: str = "No info provided"
    working_dir: str = application_settings.working_dir
    llm_skills: dict[str, str] = {}
    telegram_files: dict[str, TelegramFileMeta] = {}
    thread_messages_map: dict[int, list[Message]] = Field(default_factory=dict)
    thread_selected_llm: dict[int, SelectedModel] = Field(default_factory=dict)
    thread_selected_image_model: dict[int, SelectedModel] = Field(default_factory=dict)
    thread_selected_video_model: dict[int, SelectedModel] = Field(
        default_factory=dict, description="Thread ID to the video model selected in it."
    )
    selected_video_provider_name: str | None = Field(
        default=None, description="Provider selected for video generation, if any."
    )
    thread_names: dict[int, str] = Field(default_factory=dict)
    thread_working_dirs: dict[int, str] = Field(default_factory=dict)
    thread_notes: dict[int, str] = Field(default_factory=dict)
    thread_usage: dict[int, ThreadUsageRecord] = Field(
        default_factory=dict, description="Thread ID to the last provider-measured prompt size recorded in it."
    )
    thread_forks: dict[int, ThreadForkInfo] = Field(
        default_factory=dict, description="Thread ID to the fork lineage record linking the thread to its parent."
    )

    # Failure-aware cache for User.get_available_models, shared by every
    # User instance of the same account (keyed by user id, not object repr).
    # ``_models_cache`` holds (expires_at, models) for successful aggregates,
    # ``_models_cache_backup`` keeps the last successful aggregate without a
    # TTL so it can be served stale when every provider later fails, and
    # ``_models_failure_cooldowns`` holds cooldown deadlines after a
    # total-enumeration failure.
    _models_cache: ClassVar[dict[ModelsCacheKey, tuple[float, list[ModelChangeSchema]]]] = {}
    _models_cache_backup: ClassVar[dict[ModelsCacheKey, list[ModelChangeSchema]]] = {}
    _models_failure_cooldowns: ClassVar[dict[ModelsCacheKey, float]] = {}

    @property
    def providers(self) -> "RegisteredProviders":
        from chibi.services.providers import RegisteredProviders

        return RegisteredProviders(user_api_keys={name.lower(): key for name, key in self.tokens.items()})

    def get_active_image_provider(self, thread_id: int) -> "Provider":
        provider_name: str | None = None

        if selected_image_model := self.thread_selected_image_model.get(thread_id):
            provider_name = selected_image_model.provider_name

        elif self.selected_image_provider_name:
            provider_name = self.selected_image_provider_name
            self.thread_selected_image_model[thread_id] = SelectedModel(
                name=self.selected_image_model_name, provider_name=provider_name
            )

        elif self.providers.first_image_generation_ready:
            provider_name = self.providers.first_image_generation_ready.name

        else:
            raise NoProviderSelectedError

        if not provider_name:
            raise NoProviderSelectedError

        if provider := self.providers.get(provider_name=provider_name):
            return provider

        raise NoProviderSelectedError

    def get_active_image_model(self, thread_id: int) -> str | None:
        if selected_model := self.thread_selected_image_model.get(thread_id):
            return selected_model.name
        return None

    def get_active_video_provider(self, thread_id: int) -> "Provider":
        """Resolve the video provider for the thread.

        Args:
            thread_id: Thread whose provider selection is checked first.

        Returns:
            The selected or first available video provider instance.

        Raises:
            NoProviderSelectedError: If no video-capable provider can be resolved.
        """
        provider_name: str | None = None

        if selected_video_model := self.thread_selected_video_model.get(thread_id):
            provider_name = selected_video_model.provider_name

        elif self.selected_video_provider_name:
            provider_name = self.selected_video_provider_name

        elif self.providers.first_video_generation_ready:
            provider_name = self.providers.first_video_generation_ready.name

        else:
            raise NoProviderSelectedError

        if not provider_name:
            raise NoProviderSelectedError

        if provider := self.providers.get(provider_name=provider_name):
            return provider

        raise NoProviderSelectedError

    def get_active_video_model(self, thread_id: int) -> str | None:
        """Return the video model selected for the thread, or None if not chosen.

        Args:
            thread_id: Thread whose model selection is checked.

        Returns:
            The selected video model name, or None.
        """
        if selected_model := self.thread_selected_video_model.get(thread_id):
            return selected_model.name
        return None

    @property
    def stt_provider(self) -> "Provider":
        if gpt_settings.stt_provider:
            if provider := self.providers.get(gpt_settings.stt_provider):
                return provider
        if provider := self.providers.first_stt_ready:
            return provider
        raise ValueError("No stt-provider found.")

    @property
    def tts_provider(self) -> "Provider":
        if gpt_settings.tts_provider:
            if provider := self.providers.get(gpt_settings.tts_provider):
                return provider
        if provider := self.providers.first_tts_ready:
            return provider
        raise ValueError("No tts-provider found.")

    @property
    def vision_provider(self) -> "Provider":
        if gpt_settings.vision_provider:
            if provider := self.providers.get(gpt_settings.vision_provider):
                return provider
        if provider := self.providers.first_vision_ready:
            return provider
        raise ValueError("No vision-ready provider found.")

    @property
    def ocr_provider(self) -> "Provider":
        if gpt_settings.ocr_provider:
            if provider := self.providers.get(gpt_settings.ocr_provider):
                return provider
        if provider := self.providers.first_ocr_ready:
            return provider
        raise ValueError("No OCR-ready provider found.")

    @property
    def moderation_provider(self) -> "Provider":
        if gpt_settings.moderation_provider:
            if provider := self.providers.get(gpt_settings.moderation_provider):
                return provider
        if provider := self.providers.first_moderation_ready:
            return provider
        raise ValueError("No moderation-provider found.")

    def get_thread_selected_provider_name(self, thread_id: int) -> str | None:
        if selected_llm := self.thread_selected_llm.get(thread_id):
            return selected_llm.provider_name
        return None

    @property
    def first_chat_ready_provider_name(self) -> str | None:
        if provider := self.providers.first_chat_ready:
            return provider.name
        return None

    def get_active_llm_provider(self, thread_id: int) -> "Provider":
        """Resolve the provider a thread's LLM requests go to.

        Falls back from the thread-level selection to the configured default
        provider and, finally, to the first provider that is ready for chat.

        Args:
            thread_id: The ID of the thread to resolve the provider for.

        Returns:
            The resolved provider.

        Raises:
            NoProviderSelectedError: If no provider name resolves to a usable provider.
        """
        provider: Optional["Provider"] = None

        thread_selected_provider_name = self.get_thread_selected_provider_name(thread_id=thread_id)
        for provider_name in [
            thread_selected_provider_name,
            gpt_settings.default_provider,
            self.first_chat_ready_provider_name,
        ]:
            if not provider_name:
                continue

            if provider := self.providers.get(provider_name=provider_name):
                break

        if not provider:
            raise NoProviderSelectedError

        return provider

    def get_active_llm_model(self, thread_id: int) -> str | None:
        """Resolve the model a thread's LLM requests use.

        Args:
            thread_id: The ID of the thread to resolve the model for.

        Returns:
            The thread-selected model name, the configured default model, or
            None when neither is set. Call sites fall back to the resolved
            provider's default model in that case.
        """
        if selected_model := self.thread_selected_llm.get(thread_id):
            return selected_model.name
        return gpt_settings.default_model

    def get_effective_working_dir(self, thread_id: int | None) -> str:
        """Resolve the working directory for a thread.

        Follows the same fallback chain as LLM selection: a thread-scoped
        override wins, then the legacy user-level directory, then the
        application-wide default. The stored value is returned as-is —
        normalization (e.g. expanduser) happens only on write.

        Args:
            thread_id: The ID of the thread, or None to skip thread-level lookup.

        Returns:
            The effective working directory value.
        """
        if thread_id is not None and (thread_wd := self.thread_working_dirs.get(thread_id)):
            return thread_wd
        if self.working_dir:
            return self.working_dir
        return application_settings.working_dir

    def _models_cache_key(self, image_generation: bool, video_generation: bool) -> ModelsCacheKey:
        """Build the stable cache key for this user's model listing."""
        return (self.id, image_generation, video_generation)

    def invalidate_models_cache(self) -> None:
        """Drop every cached models listing belonging to this user."""
        for cache in (self._models_cache, self._models_cache_backup, self._models_failure_cooldowns):
            for key in [cache_key for cache_key in cache if cache_key[0] == self.id]:
                cache.pop(key, None)

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema]:
        """Enumerate the models of every provider configured for the user.

        Results are cached per user id for ``MODELS_CACHE_TTL_SECONDS``. A
        provider that returned None failed to enumerate its models.

        Partial failure (at least one provider failed): the successful
        subset is served but NOT cached, so a transient provider failure is
        never persisted as an incomplete listing.

        Total failure (every provider failed): the last successful
        aggregate is served stale, even past its TTL, and a short cooldown
        suppresses re-fetching the providers. With no previous good value a
        ``ModelsUnavailableError`` is raised and nothing is cached.

        Args:
            image_generation: Whether to list image-generation models.
            video_generation: Whether to list video-generation models.

        Returns:
            The aggregated model listing.

        Raises:
            ModelsUnavailableError: If every provider failed and no previous
                good listing is available.
        """
        key = self._models_cache_key(image_generation=image_generation, video_generation=video_generation)
        now = time.monotonic()
        entry = self._models_cache.get(key)
        if entry and entry[0] > now:
            return entry[1]
        if self._models_failure_cooldowns.get(key, 0.0) > now:
            # Providers are in an outage cooldown: do not re-fetch them and
            # serve the previous good listing (fresh or stale) instead.
            if entry:
                return entry[1]
            if key in self._models_cache_backup:
                return self._models_cache_backup[key]
            raise ModelsUnavailableError(
                f"Model listing for user {self.id} is unavailable: every provider failed to enumerate its models"
            )

        providers = self.providers.available_instances

        async def enumerate_provider(provider: "Provider") -> list[ModelChangeSchema] | None:
            try:
                return await asyncio.wait_for(
                    provider.get_available_models(image_generation=image_generation, video_generation=video_generation),
                    timeout=MODELS_DISCOVERY_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Model enumeration for provider {} timed out after {} seconds",
                    provider.name,
                    MODELS_DISCOVERY_TIMEOUT_SECONDS,
                )
                return None

        results = await asyncio.gather(*[enumerate_provider(provider) for provider in providers])

        failed_results = [result for result in results if result is None]
        models = list(itertools.chain.from_iterable(result for result in results if result is not None))

        if not failed_results:
            expires_at = time.monotonic() + MODELS_CACHE_TTL_SECONDS
            self._models_cache[key] = (expires_at, models)
            self._models_cache_backup[key] = models
            self._models_failure_cooldowns.pop(key, None)
            return models

        if len(failed_results) == len(results):
            # Total failure: serve the last good aggregate stale and enter
            # the cooldown so an outage does not re-fetch every provider on
            # each request. Nothing is written to the fresh cache.
            self._models_failure_cooldowns[key] = time.monotonic() + MODELS_FAILURE_COOLDOWN_SECONDS
            if entry:
                return entry[1]
            if key in self._models_cache_backup:
                return self._models_cache_backup[key]
            raise ModelsUnavailableError(
                f"Model listing for user {self.id} is unavailable: every provider failed to enumerate its models"
            )

        # Partial failure: serve the successful subset this round without
        # caching it, so the next call retries the failed providers.
        return models

    @property
    def has_reached_image_limits(self) -> bool:
        if not gpt_settings.image_generations_monthly_limit:
            return False
        if str(self.id) in gpt_settings.image_generations_whitelist:
            return False
        return len(self.images) >= gpt_settings.image_generations_monthly_limit

    @property
    def has_reached_video_limits(self) -> bool:
        """Whether the user has used up their monthly video generation quota.

        Returns:
            True if the monthly video generation limit is reached for this user.
        """
        if not gpt_settings.video_generations_monthly_limit:
            return False
        if str(self.id) in gpt_settings.video_generations_whitelist:
            return False
        return len(self.videos) >= gpt_settings.video_generations_monthly_limit
