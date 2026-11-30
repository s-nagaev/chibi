"""DelegateTool target resolution: provider_and_model parsing and legacy fallback."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

import chibi.config  # noqa: F401
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema
from chibi.services.providers.tools.common import DelegateTool
from chibi.services.providers.tools.exceptions import ToolException

AVAILABLE_MODELS = [
    ModelChangeSchema(provider="Melious", name="glm-5.3-flash", image_generation=False),
    ModelChangeSchema(provider="Melious", name="deepseek-v4.1-flash", image_generation=False),
    ModelChangeSchema(provider="OpenAI", name="gpt-5.2", image_generation=False),
]


async def fake_models_available(user_id: int, **kwargs: Any) -> list[ModelChangeSchema]:
    """Fake available-models list with three provider/model combinations."""
    return AVAILABLE_MODELS


async def fake_subagent_ok(**kwargs: Any) -> ChatResponseSchema:
    """Fake subagent runner echoing back its resolution target."""
    return ChatResponseSchema(
        answer=f"{kwargs['provider_name']}/{kwargs['model_name']}",
        provider=kwargs["provider_name"],
        model=kwargs["model_name"],
        usage=None,
    )


def delegate_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build a valid delegation kwargs payload targeting thread 42.

    Args:
        overrides: Values replacing the defaults.

    Returns:
        The kwargs payload for ``DelegateTool.function``.
    """
    kwargs: dict[str, Any] = {
        "user_id": 1,
        "caller_model": "caller-model",
        "caller_provider": "caller-provider",
        "caller_storage_id": 99,
        "caller_thread_id": 42,
    }
    kwargs.update(overrides)
    return kwargs


async def delegate(**tool_args: Any) -> str:
    """Run a delegation with the standard patches and return the response.

    Args:
        **tool_args: Tool arguments forwarded to ``DelegateTool.function``.

    Returns:
        The delegated sub-agent answer.
    """
    kwargs = delegate_kwargs()
    kwargs.update(tool_args)
    with (
        patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_ok),
        patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
    ):
        result = await DelegateTool.function(**kwargs)
    return result["response"]


class TestProviderAndModelParsing:
    """The merged 'provider/model_name' parameter."""

    @pytest.mark.asyncio
    async def test_canonical_value_resolves_to_the_pair(self) -> None:
        """A well-formed 'provider/model_name' delegates to that combination."""
        answer = await delegate(prompt="do something", provider_and_model="Melious/glm-5.3-flash")

        assert answer == "Melious/glm-5.3-flash"

    @pytest.mark.asyncio
    async def test_parsing_is_fully_case_insensitive(self) -> None:
        """Any casing of provider and model resolves to the canonical pair."""
        answer = await delegate(prompt="do something", provider_and_model="MELIOUS/GLM-5.3-flash")

        assert answer == "Melious/glm-5.3-flash"

    @pytest.mark.asyncio
    async def test_surrounding_whitespace_is_tolerated(self) -> None:
        """Leading and trailing whitespace around the value is ignored."""
        answer = await delegate(prompt="do something", provider_and_model="  OpenAI / gpt-5.2  ")

        assert answer == "OpenAI/gpt-5.2"

    @pytest.mark.asyncio
    async def test_missing_separator_raises_with_available_combos(self) -> None:
        """A value without a slash enumerates the available combinations."""
        with pytest.raises(ToolException, match="provider/model_name"):
            await delegate(prompt="do something", provider_and_model="OpenAI gpt-5.2")

    @pytest.mark.asyncio
    async def test_unknown_combination_lists_available_combos(self) -> None:
        """An unknown provider or model raises with every available combination."""
        with pytest.raises(ToolException) as excinfo:
            await delegate(prompt="do something", provider_and_model="Melious/gpt-5.2")

        message = str(excinfo.value)
        assert "Melious/glm-5.3-flash" in message
        assert "Melious/deepseek-v4.1-flash" in message
        assert "OpenAI/gpt-5.2" in message


class TestLegacyFallback:
    """The deprecated provider_name/model_name pair keeps working."""

    @pytest.mark.asyncio
    async def test_legacy_pair_still_resolves(self) -> None:
        """A legacy provider/model pair delegates exactly as before."""
        answer = await delegate(prompt="do something", provider_name="OpenAI", model_name="gpt-5.2")

        assert answer == "OpenAI/gpt-5.2"

    @pytest.mark.asyncio
    async def test_legacy_pair_is_case_insensitive(self) -> None:
        """Legacy pair matching against the registry is case-insensitive too."""
        answer = await delegate(prompt="do something", provider_name="MELIOUS", model_name="GLM-5.3-FLASH")

        assert answer == "Melious/glm-5.3-flash"

    @pytest.mark.asyncio
    async def test_half_pair_raises(self) -> None:
        """Only one of the legacy pair is rejected with guidance."""
        with pytest.raises(ToolException, match="provider_and_model"):
            await delegate(prompt="do something", model_name="gpt-5.2")

    @pytest.mark.asyncio
    async def test_no_target_falls_back_to_caller_context(self) -> None:
        """With no target arguments the caller's own provider/model is used."""
        answer = await delegate(prompt="do something")

        assert answer == "caller-provider/caller-model"


class TestPrecedence:
    """provider_and_model wins when both forms are supplied."""

    @pytest.mark.asyncio
    async def test_provider_and_model_wins_over_legacy_pair(self) -> None:
        """When both forms are given, only provider_and_model is honored."""
        answer = await delegate(
            prompt="do something",
            provider_and_model="OpenAI/gpt-5.2",
            provider_name="Melious",
            model_name="glm-5.3-flash",
        )

        assert answer == "OpenAI/gpt-5.2"

    @pytest.mark.asyncio
    async def test_provider_and_model_wins_over_broken_legacy_pair(self) -> None:
        """A valid provider_and_model rescues an unknown legacy pair."""
        answer = await delegate(
            prompt="do something",
            provider_and_model="OpenAI/gpt-5.2",
            provider_name="Nope",
            model_name="nonsense",
        )

        assert answer == "OpenAI/gpt-5.2"
