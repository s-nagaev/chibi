"""DelegateTool target resolution: provider_and_model parsing and legacy rejection."""

from __future__ import annotations

from typing import Any, cast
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
    ModelChangeSchema(provider="Gemini", name="models/gemini-3.8-flash", image_generation=False),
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
    async def test_split_happens_on_the_first_slash_only(self) -> None:
        """A model name containing slashes survives the split on the first '/'."""
        answer = await delegate(prompt="do something", provider_and_model="Gemini/models/gemini-3.8-flash")

        assert answer == "Gemini/models/gemini-3.8-flash"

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


class TestLegacyParamsRejected:
    """The removed provider_name/model_name pair is refused with guidance."""

    @pytest.mark.asyncio
    async def test_legacy_pair_is_rejected(self) -> None:
        """Passing the full legacy pair raises instead of delegating."""
        with pytest.raises(ToolException, match="provider_and_model"):
            await delegate(prompt="do something", provider_name="OpenAI", model_name="gpt-5.2")

    @pytest.mark.asyncio
    async def test_half_legacy_pair_is_rejected(self) -> None:
        """A single legacy field is rejected with the same guidance."""
        with pytest.raises(ToolException, match="provider_and_model"):
            await delegate(prompt="do something", model_name="gpt-5.2")

    @pytest.mark.asyncio
    async def test_legacy_pair_alongside_provider_and_model_is_rejected(self) -> None:
        """Legacy fields are refused even when provider_and_model is also given."""
        with pytest.raises(ToolException, match="no longer supported"):
            await delegate(
                prompt="do something",
                provider_and_model="OpenAI/gpt-5.2",
                provider_name="Melious",
                model_name="glm-5.3-flash",
            )

    @pytest.mark.asyncio
    async def test_error_names_the_replacement_parameter(self) -> None:
        """The rejection message names provider_and_model and its format."""
        with pytest.raises(ToolException) as excinfo:
            await delegate(prompt="do something", provider_name="OpenAI", model_name="gpt-5.2")

        message = str(excinfo.value)
        assert "no longer supported" in message
        assert "provider_and_model" in message
        assert "provider/model_name" in message

    @pytest.mark.asyncio
    async def test_legacy_params_are_not_in_the_tool_schema(self) -> None:
        """The declared schema exposes provider_and_model, not the legacy pair."""
        parameters = DelegateTool.definition["function"]["parameters"]
        properties = cast(dict[str, Any], parameters["properties"])

        assert "provider_and_model" in properties
        assert "provider_name" not in properties
        assert "model_name" not in properties

    @pytest.mark.asyncio
    async def test_no_target_falls_back_to_caller_context(self) -> None:
        """With no target arguments the caller's own provider/model is used."""
        answer = await delegate(prompt="do something")

        assert answer == "caller-provider/caller-model"


class TestEmptyModelsList:
    """The empty live-models list gets its own actionable error."""

    @staticmethod
    async def delegate_with_empty_models(**tool_args: Any) -> None:
        """Run a delegation against an empty available-models list.

        Args:
            **tool_args: Tool arguments forwarded to ``DelegateTool.function``.
        """
        kwargs = delegate_kwargs()
        kwargs.update(tool_args)
        with patch(
            "chibi.services.providers.tools.common.get_models_available_to_user",
            return_value=[],
        ):
            await DelegateTool.function(**kwargs)

    @pytest.mark.asyncio
    async def test_empty_list_raises_without_combos(self) -> None:
        """An empty available-models list points at the user's provider keys."""
        with pytest.raises(ToolException) as excinfo:
            await self.delegate_with_empty_models(prompt="do something", provider_and_model="Melious/glm-5.3-flash")

        message = str(excinfo.value)
        assert "No models" in message
        assert "API key" in message
        assert "Available combinations" not in message

    @pytest.mark.asyncio
    async def test_empty_list_rejection_mentions_the_user(self) -> None:
        """The message directs the agent to ask the user to fix the keys."""
        with pytest.raises(ToolException) as excinfo:
            await self.delegate_with_empty_models(prompt="do something", provider_and_model="whatever/model")

        assert "ask the user" in str(excinfo.value).lower()

    @pytest.mark.asyncio
    async def test_malformed_value_on_empty_list_reports_the_missing_models(self) -> None:
        """Even a bad target value fails on the empty list, not on the format."""
        with pytest.raises(ToolException, match="No models"):
            await self.delegate_with_empty_models(prompt="do something", provider_and_model="no separator")
