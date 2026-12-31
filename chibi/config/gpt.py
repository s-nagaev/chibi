from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from chibi.config import application_settings
from chibi.constants import _RENAME_CLIENTS, IMAGE_ASPECT_RATIO_LITERAL, get_llm_prompt


class GPTSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    alibaba_key: str | None = Field(alias="ALIBABA_API_KEY", default=None)
    anthropic_key: str | None = Field(alias="ANTHROPIC_API_KEY", default=None)
    open_router_key: str | None = Field(alias="OPENROUTER_API_KEY", default=None)
    cloudflare_account_id: str | None = Field(alias="CLOUDFLARE_ACCOUNT_ID", default=None)
    cloudflare_key: str | None = Field(alias="CLOUDFLARE_API_KEY", default=None)
    # Legacy aliases feeding the built-in "CustomOpenAI" compatible instance;
    # prefer the OPENAICOMPATIBLE_<NAME>_* scheme.
    customopenai_key: str | None = Field(alias="CUSTOMOPENAI_API_KEY", default=None)
    customopenai_url: str = Field(alias="CUSTOMOPENAI_URL", default="http://localhost:1234/v1")
    deepseek_key: str | None = Field(alias="DEEPSEEK_API_KEY", default=None)
    gemini_key: str | None = Field(alias="GEMINI_API_KEY", default=None)
    grok_key: str | None = Field(alias="GROK_API_KEY", default=None)
    mistralai_key: str | None = Field(alias="MISTRALAI_API_KEY", default=None)
    moonshotai_key: str | None = Field(alias="MOONSHOTAI_API_KEY", default=None)
    melious_key: str | None = Field(alias="MELIOUS_API_KEY", default=None)
    lyceum_key: str | None = Field(alias="LYCEUM_API_KEY", default=None)
    greenpt_key: str | None = Field(alias="GREENPT_API_KEY", default=None)
    novita_key: str | None = Field(alias="NOVITA_AI_API_KEY", default=None)
    xiaomi_mimo_key: str | None = Field(alias="MIMO_API_KEY", default=None)
    cheaperinference_key: str | None = Field(alias="CHEAPERINFERENCE_API_KEY", default=None)
    deepinfra_key: str | None = Field(alias="DEEPINFRA_API_KEY", default=None)
    together_key: str | None = Field(alias="TOGETHER_API_KEY", default=None)
    fireworks_key: str | None = Field(alias="FIREWORKS_API_KEY", default=None)
    nebius_key: str | None = Field(alias="NEBIUS_API_KEY", default=None)
    baseten_key: str | None = Field(alias="BASETEN_API_KEY", default=None)
    sambanova_key: str | None = Field(alias="SAMBANOVA_API_KEY", default=None)
    siliconflow_key: str | None = Field(alias="SILICONFLOW_API_KEY", default=None)
    parasail_key: str | None = Field(alias="PARASAIL_API_KEY", default=None)
    featherless_key: str | None = Field(alias="FEATHERLESS_API_KEY", default=None)
    entrim_key: str | None = Field(alias="ENTRIM_API_KEY", default=None)
    openai_key: str | None = Field(alias="OPENAI_API_KEY", default=None)
    suno_key: str | None = Field(alias="SUNO_API_ORG_API_KEY", default=None)
    elevenlabs_api_key: str | None = Field(alias="ELEVEN_LABS_API_KEY", default=None)
    minimax_api_key: str | None = Field(alias="MINIMAX_API_KEY", default=None)
    zhipuai_key: str | None = Field(alias="ZHIPUAI_API_KEY", default=None)
    stepfun_key: str | None = Field(alias="STEPFUN_API_KEY", default=None)

    frequency_penalty: float = Field(default=0)
    max_tokens: int = Field(default=32000)
    presence_penalty: float = Field(default=0)
    temperature: float = Field(default=1)

    backoff_factor: float = Field(default=0.5)
    retries: int = Field(default=3)
    timeout: int = Field(default=180)

    image_generations_monthly_limit: int = Field(alias="IMAGE_GENERATIONS_LIMIT", default=0)
    image_n_choices: int = Field(default=1, ge=1, le=4)
    image_quality: Literal["standard", "hd", "low", "medium", "high", "auto"] = Field(default="auto")
    image_aspect_ratio: IMAGE_ASPECT_RATIO_LITERAL = Field(default="16:9")
    image_size_nano_banana: Literal["1K", "2K", "4K"] = Field(default="2K")
    image_size_alibaba: str = "1664*928"
    image_size_openai: Literal["1024x1024", "1536x1024", "1024x1536", "auto"] = "1536x1024"

    video_generations_monthly_limit: int = Field(
        alias="VIDEO_GENERATIONS_LIMIT",
        default=0,
        description="Maximum video generations per user per month; 0 disables the limit.",
    )

    default_model: str | None = Field(default=None)
    default_provider: str | None = Field(default=None)

    stt_provider: str | None = Field(default=None)
    stt_model: str | None = Field(default=None)

    tts_provider: str | None = Field(default=None)
    tts_model: str | None = Field(default=None)
    tts_voice: str | None = Field(default=None)

    vision_provider: str | None = Field(default=None)
    vision_model: str | None = Field(default=None)

    ocr_provider: str | None = Field(default=None)

    moderation_provider: str | None = Field(default=None)
    moderation_model: str | None = Field(default=None)

    max_conversation_age_minutes: int = Field(
        default=0,
        description=(
            "How long (in minutes) a chat message stays in the stored history before it expires. "
            "0 keeps messages forever: they never expire and messages stored earlier under a "
            "finite value become permanent on the next start."
        ),
    )
    reactive_context_recovery: bool = Field(
        default=True,
        description=(
            "When True and a provider rejects a request because the context window is exceeded, "
            "automatically summarize the conversation history and retry the turn exactly once at the "
            "single provider call site (the reactive backstop behind the pre-call context-budget guard). "
            "When False, an overflow error is presented as-is."
        ),
    )
    context_forced_compaction_enabled: bool = Field(
        alias="CONTEXT_FORCED_COMPACTION_ENABLED",
        default=True,
        description=(
            "When True, every thread is re-measured after an answer has been delivered and, once "
            "the measured context reaches the forced compaction threshold "
            "(min(max_history_tokens, the model's context window; max_history_tokens when the "
            "window does not resolve), the conversation is "
            "unconditionally compacted by the active provider in the background. The check is "
            "fire-and-forget: it never delays, breaks or alters the delivered answer. Independent "
            "of reactive_context_recovery, which stays the backstop for a provider-rejected "
            "oversized request."
        ),
    )
    max_history_tokens: int = Field(
        default=200000,
        description=(
            "Fallback context threshold (in tokens) of the *real* provider-reported "
            "prompt size. The context guards compare the measured request "
            "against the model window minus the summarizer output reservation "
            "and fall back to this value when the window cannot be resolved; "
            "the post-answer forced compaction fires at "
            "min(max_history_tokens, window), so reaching this value triggers "
            "it unconditionally, capped by the model's context window where "
            "it is known. It is also the denominator of the approximate_context_size "
            "percentage in the per-turn context note. The value reflects the entire "
            "outgoing request (system prompt, activated skills, tool schemas, "
            "tool-call arguments, per-message structural overhead, and conversation "
            "content) rather than an estimate of the conversation history alone. The "
            "default of 200000 aligns with the largest commonly-supported context "
            "window; deployments that only use small-window models (128k or less) "
            "should set an explicit lower value."
        ),
    )
    context_size_warning_threshold: int = Field(alias="CONTEXT_SIZE_WARNING_THRESHOLD", default=50, ge=0, le=100)

    image_generations_whitelist_raw: str | None = Field(alias="IMAGE_GENERATIONS_WHITELIST", default=None)
    video_generations_whitelist_raw: str | None = Field(
        alias="VIDEO_GENERATIONS_WHITELIST",
        default=None,
        description="Comma-separated user IDs exempt from the video generation monthly limit.",
    )
    models_whitelist_raw: str | None = Field(alias="MODELS_WHITELIST", default=None)
    models_blacklist_raw: str | None = Field(alias="MODELS_BLACKLIST", default=None)
    image_models_whitelist_raw: str | None = Field(
        alias="IMAGE_MODELS_WHITELIST",
        default=None,
        description=(
            "Comma-separated list of image generation models the bot is allowed to use. When set, image model "
            "listings and image generation are limited to these models, and MODELS_WHITELIST / MODELS_BLACKLIST "
            "do not apply to image models. When unset, image models follow MODELS_WHITELIST / MODELS_BLACKLIST."
        ),
    )
    proxy: str | None = Field(default=None)
    public_mode: bool = Field(default=False)
    show_llm_thoughts: bool = Field(default=False)
    anthropic_thinking_budget: int = Field(
        default=10000,
        description=(
            "Thinking budget in tokens for the Anthropic-compatible provider path (Anthropic, MiniMax, "
            "AnthropicCompatible). The default of 10000 requests summarized thinking with that budget, so "
            "thinking is on out of the box; set it to 0 to disable thinking and send no thinking parameter at "
            "all. A value above 0 is clamped to the request output cap minus 1024. Thinking is disabled with a "
            "warning when the clamp would fall below Anthropic's 1024 minimum."
        ),
    )

    terminal_auto_background_after_seconds: float = Field(
        default=5.0,
        description=(
            "Seconds a terminal command started by the master agent may run before the call is detached "
            "into a background task: the model is answered immediately and the command result is delivered "
            "to the user when it finishes. Applies to run_command_in_terminal calls that were not asked to "
            "run in the background, and never to sub-agent calls. 0 disables detaching."
        ),
    )
    filesystem_access: bool = Field(default=False)
    allow_delegation: bool = Field(default=True)
    force_terminal_tool_choice: bool = Field(
        default=False,
        description=(
            "When True, agent-loop requests that carry a user interface (and therefore offer the "
            "terminal tools say/ack_silently) ask the provider at the protocol level to end the turn "
            "with a tool call instead of prose (per-adapter forced tool_choice). Forcing is an "
            "OPTIMISATION only: the turn-end validator is the guarantee, and a backend that ignores "
            "the forced choice still produces a correct, validated turn. Keep OFF until the task-6 "
            "loop-trap regression exists: forcing is the empirically identified trigger of the "
            "infinite-ack loop (recon C7: say() -> tool result -> ack_silently() -> ... with no "
            "natural stop). One switch covers all five adapter paths."
        ),
    )
    llm_role_raw: str | None = Field(alias="LLM_ROLE", default=None)
    failover_chain_master_raw: str | None = Field(
        alias="FAILOVER_CHAIN_MASTER",
        default="auto",
        description="FAILOVER_CHAIN_MASTER: 'auto' (default), 'disabled', or an ordered 'provider/model' chain.",
    )
    failover_chain_subagent_raw: str | None = Field(
        alias="FAILOVER_CHAIN_SUBAGENT",
        default="auto",
        description=("FAILOVER_CHAIN_SUBAGENT: 'auto' (default), 'disabled', or an ordered 'provider/model' chain."),
    )

    delegate_task_timeout: int | None = Field(default=None)
    tools_whitelist_raw: str | None = Field(alias="TOOLS_WHITELIST", default=None)

    google_search_api_key: str | None = Field(default=None)
    google_search_cx: str | None = Field(default=None)
    jina_api_key: str | None = Field(alias="JINA_API_KEY", default=None)

    @property
    def google_search_client_set(self) -> bool:
        return bool(self.google_search_api_key) and bool(self.google_search_cx)

    @property
    def llm_role(self) -> str | None:
        """Return the free-form role/persona text configured via ``LLM_ROLE``.

        The value is arbitrary operator-supplied prose; there is no fixed set of
        roles. Returns the stripped text, or ``None`` when unset/blank so the
        default agent behavior is preserved.
        """
        if not self.llm_role_raw or not self.llm_role_raw.strip():
            return None
        return self.llm_role_raw.strip()

    @property
    def assistant_prompt(self) -> str:
        return get_llm_prompt(
            filesystem_access=self.filesystem_access,
            allow_delegation=self.allow_delegation,
            role=self.llm_role,
            thread_naming=application_settings.client in _RENAME_CLIENTS,
        )

    @property
    def models_whitelist(self) -> list[str]:
        return [x.strip() for x in self.models_whitelist_raw.split(",")] if self.models_whitelist_raw else []

    @property
    def models_blacklist(self) -> list[str]:
        return [x.strip() for x in self.models_blacklist_raw.split(",")] if self.models_blacklist_raw else []

    @property
    def image_models_whitelist(self) -> list[str]:
        return (
            [x.strip() for x in self.image_models_whitelist_raw.split(",")] if self.image_models_whitelist_raw else []
        )

    @property
    def image_generations_whitelist(self) -> list[str]:
        return (
            [x.strip() for x in self.image_generations_whitelist_raw.split(",")]
            if self.image_generations_whitelist_raw
            else []
        )

    @property
    def video_generations_whitelist(self) -> list[str]:
        return (
            [x.strip() for x in self.video_generations_whitelist_raw.split(",")]
            if self.video_generations_whitelist_raw
            else []
        )

    @property
    def tools_whitelist(self) -> list[str]:
        return [x.strip() for x in self.tools_whitelist_raw.split(",")] if self.tools_whitelist_raw else []

    @property
    def messages_ttl(self) -> int:
        return self.max_conversation_age_minutes * 60


@lru_cache()
def _get_gpt_settings() -> GPTSettings:
    return GPTSettings()


gpt_settings: GPTSettings = _get_gpt_settings()
