"""Tests for the image-generation capability registry and normalization layer."""

import pytest

from chibi.services.image_capabilities import (
    GEMINI_ASPECTS_BASE,
    GEMINI_ASPECTS_EXTENDED,
    GPT_IMAGE_PRESETS,
    GROK_ASPECTS,
    ImageCapability,
    QualityLevel,
    Resolution,
    ResolvedSize,
    get_capability,
    normalize_aspect,
    normalize_quality,
    parse_resolution,
    resolve_image_params,
    resolve_size,
    validate_size,
)


class TestParseResolution:
    def test_uppercase_tier(self) -> None:
        assert parse_resolution("2K").tier == "2K"

    def test_lowercase_tier(self) -> None:
        assert parse_resolution("1k").tier == "1K"

    def test_half_tier(self) -> None:
        assert parse_resolution("1.5k").tier == "1.5K"

    def test_pixel_tier(self) -> None:
        assert parse_resolution("512px").tier == "512px"

    def test_auto(self) -> None:
        parsed = parse_resolution("auto")
        assert parsed.auto is True
        assert parsed.tier is None

    def test_x_separator(self) -> None:
        parsed = parse_resolution("1536x1024")
        assert (parsed.width, parsed.height) == (1536, 1024)

    def test_asterisk_separator(self) -> None:
        parsed = parse_resolution("1664*928")
        assert (parsed.width, parsed.height) == (1664, 928)

    def test_unicode_multiply_separator(self) -> None:
        parsed = parse_resolution("2048×1152")
        assert (parsed.width, parsed.height) == (2048, 1152)

    def test_garbage_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_resolution("huge")

    def test_unknown_tier_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_resolution("3k")

    def test_non_positive_dimensions_raise(self) -> None:
        with pytest.raises(ValueError):
            parse_resolution("0x100")


class TestGetCapability:
    def test_gemini_3_pro(self) -> None:
        capability = get_capability("Gemini", "models/gemini-3-pro-image")
        assert capability is not None
        assert capability.family == "gemini-3-pro-image"
        assert capability.resolution_tiers == ("1K", "2K", "4K")
        assert capability.aspect_ratios == GEMINI_ASPECTS_BASE
        assert capability.aspect_ratios is not None
        assert len(capability.aspect_ratios) == 10

    def test_gemini_nano_banana_2_1(self) -> None:
        capability = get_capability("Gemini", "gemini-nano-banana-2.1")
        assert capability is not None
        assert capability.aspect_ratios == GEMINI_ASPECTS_EXTENDED
        assert capability.aspect_ratios is not None
        assert len(capability.aspect_ratios) == 14

    def test_gemini_3_1_flash_image(self) -> None:
        capability = get_capability("Gemini", "gemini-3.1-flash-image")
        assert capability is not None
        assert capability.family == "gemini-3.1-flash-image"
        assert capability.resolution_tiers == ("512px", "1K", "2K", "4K")
        assert capability.aspect_ratios is not None
        assert len(capability.aspect_ratios) == 14

    def test_gemini_3_1_flash_lite_image_1k_only(self) -> None:
        capability = get_capability("Gemini", "gemini-3.1-flash-lite-image")
        assert capability is not None
        assert capability.resolution_tiers == ("1K",)
        assert capability.max_side == 1024
        assert capability.aspect_ratios is not None
        assert len(capability.aspect_ratios) == 14

    def test_gemini_legacy_2_5_flash_image_1k_only(self) -> None:
        capability = get_capability("Gemini", "gemini-2.5-flash-image")
        assert capability is not None
        assert capability.resolution_tiers == ("1K",)

    def test_openai_gpt_image_2(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        assert capability is not None
        assert capability.accepts_quality("high")
        assert not capability.accepts_quality("xhigh")
        assert capability.max_side == 3840
        assert capability.side_multiple == 16

    def test_openai_gpt_image_2_5_supports_xhigh_and_max(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2.5")
        assert capability is not None
        assert capability.accepts_quality("xhigh")
        assert capability.accepts_quality("max")

    def test_gpt_image_2_pattern_does_not_match_2_5(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2.5")
        assert capability is not None
        assert capability.family == "gpt-image-2.5/2.6"

    def test_seedream(self) -> None:
        capability = get_capability("Replicate", "seedream-4.0")
        assert capability is not None
        assert capability.max_side == 4096

    def test_grok_imagine(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        assert capability is not None
        assert capability.family == "grok-imagine"
        assert capability.resolution_tiers == ("1K", "2K")
        assert capability.default_tier == "1K"
        assert capability.aspect_ratios is not None
        assert len(capability.aspect_ratios) == 15
        assert capability.aspect_ratios == GROK_ASPECTS

    def test_grok_imagine_2_0_quality_family(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-2.0")
        assert capability is not None
        assert capability.family == "grok-imagine-2.0"
        assert capability.accepts_quality("low")
        assert capability.accepts_quality("medium")
        assert capability.accepts_quality("auto")
        assert not capability.accepts_quality("high")
        assert capability.resolution_tiers == ("1K", "2K")

    def test_grok_aspect_enum_matches_live_docs(self) -> None:
        assert "19.5:9" in GROK_ASPECTS
        assert "5:2" in GROK_ASPECTS
        assert "1:3" not in GROK_ASPECTS
        assert "4:5" not in GROK_ASPECTS

    def test_flux_2_any_provider(self) -> None:
        capability = get_capability("Together", "FLUX.2-pro")
        assert capability is not None
        assert capability.min_side == 64
        assert capability.max_pixels == 4_194_304
        assert capability.aspect_ratios is None

    def test_alibaba_qwen_image(self) -> None:
        capability = get_capability("Alibaba", "qwen-image-plus")
        assert capability is not None
        assert capability.default_size_field == "image_size_alibaba"
        assert capability.default_size == "1664*928"

    def test_unknown_provider_model_returns_none(self) -> None:
        assert get_capability("CustomOpenAI", "some-obscure-model") is None

    def test_wrong_provider_restriction(self) -> None:
        assert get_capability("OpenAI", "qwen-image-plus") is None

    def test_gemini_prefix_stripped(self) -> None:
        assert get_capability("Gemini", "gemini-3-pro-image") is get_capability("Gemini", "models/gemini-3-pro-image")


class TestNormalizeQuality:
    def test_none_uses_default(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, warnings = normalize_quality(None, capability)
        assert effective == "auto"
        assert warnings == ()

    def test_supported_value_passes_through(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, warnings = normalize_quality("high", capability)
        assert effective == "high"
        assert warnings == ()

    def test_xhigh_downgrades_on_gpt_image_2(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, warnings = normalize_quality("xhigh", capability)
        assert effective == "high"
        assert len(warnings) == 1

    def test_max_downgrades_on_gpt_image_2(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, _ = normalize_quality("max", capability)
        assert effective == "high"

    def test_max_supported_on_gpt_image_2_5(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2.5")
        effective, warnings = normalize_quality("max", capability)
        assert effective == "max"
        assert warnings == ()

    def test_hd_alias(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, _ = normalize_quality("hd", capability)
        assert effective == "high"

    def test_standard_alias(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, _ = normalize_quality("standard", capability)
        assert effective == "medium"

    def test_no_quality_support_family(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_quality("high", capability)
        assert effective is None
        assert len(warnings) == 1

    def test_grok_limited_set(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-2.0")
        effective, _ = normalize_quality("high", capability)
        assert effective == "medium"

    def test_grok_non_2_0_has_no_quality(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        effective, warnings = normalize_quality("high", capability)
        assert effective is None
        assert len(warnings) == 1

    def test_unknown_capability(self) -> None:
        effective, warnings = normalize_quality("high", None)
        assert effective is None
        assert len(warnings) == 1

    def test_unknown_capability_no_request(self) -> None:
        effective, warnings = normalize_quality(None, None)
        assert effective is None
        assert warnings == ()


class TestNormalizeAspect:
    def test_none_uses_default(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_aspect(None, capability)
        assert effective == "16:9"
        assert warnings == ()

    def test_supported_value(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_aspect("4:3", capability)
        assert effective == "4:3"
        assert warnings == ()

    def test_unsupported_value_uses_closest(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_aspect("7:5", capability)
        assert effective in GEMINI_ASPECTS_BASE
        assert len(warnings) == 1

    def test_extended_aspect_on_pro_family(self) -> None:
        capability = get_capability("Gemini", "gemini-nano-banana-2.1")
        effective, warnings = normalize_aspect("8:1", capability)
        assert effective == "8:1"
        assert warnings == ()

    def test_extended_aspect_downgrades_on_base_family(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_aspect("8:1", capability)
        assert effective in GEMINI_ASPECTS_BASE
        assert len(warnings) == 1

    def test_malformed_value_falls_back_to_default(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        effective, warnings = normalize_aspect("wide", capability)
        assert effective == "16:9"
        assert len(warnings) == 1

    def test_out_of_range_clamped(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, warnings = normalize_aspect("4:1", capability)
        assert effective == "3:1"
        assert len(warnings) == 1

    def test_in_range_passes_for_wxh_only(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        effective, warnings = normalize_aspect("5:3", capability)
        assert effective == "5:3"
        assert warnings == ()

    def test_unknown_capability(self) -> None:
        effective, warnings = normalize_aspect("16:9", None)
        assert effective is None
        assert len(warnings) == 1


class TestValidateSize:
    def test_valid_preset(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        assert validate_size(capability, 1536, 1024) == ()

    def test_side_above_max(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 4000, 1000)
        assert any("maximum" in issue for issue in issues)

    def test_wrong_multiple(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 1001, 1024)
        assert any("multiples of 16" in issue for issue in issues)

    def test_too_few_pixels(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 512, 512)
        assert any("below minimum" in issue for issue in issues)

    def test_too_many_pixels(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 3840, 2200)
        assert any("above maximum" in issue for issue in issues)

    def test_aspect_out_of_range(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 3200, 800)
        assert any("outside range" in issue for issue in issues)

    def test_non_positive(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        issues = validate_size(capability, 0, 1024)
        assert len(issues) == 1

    def test_flux_min_side(self) -> None:
        capability = get_capability("Together", "FLUX.2-pro")
        assert validate_size(capability, 64, 64) == ()
        issues = validate_size(capability, 32, 512)
        assert any("minimum" in issue for issue in issues)

    def test_unknown_capability(self) -> None:
        issues = validate_size(None, 1024, 1024)
        assert len(issues) == 1


class TestResolveSizeCombinations:
    def test_aspect_plus_tier_gpt_image_16x9_2k(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="16:9", resolution="2K")
        assert (size.width, size.height) == (2048, 1152)

    def test_aspect_plus_tier_uses_preset_when_exact(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="1:1", resolution="1K")
        assert (size.width, size.height) == (1024, 1024)

    def test_aspect_plus_tier_preset_3x2(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="3:2", resolution="1K")
        assert (size.width, size.height) == (1536, 1024)
        assert (size.width, size.height) in GPT_IMAGE_PRESETS

    def test_4k_clamped_to_openai_max_side(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="16:9", resolution="4K")
        assert size.width is not None and size.height is not None
        assert max(size.width, size.height) == 3840
        assert (size.width, size.height) == (3840, 2160)

    def test_1k_16x9_meets_min_pixels(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="16:9", resolution="1K")
        assert size.width is not None and size.height is not None
        assert size.width * size.height >= 655_360

    def test_explicit_size_wins_over_aspect(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, aspect="9:16", resolution="1536x1024")
        assert (size.width, size.height) == (1536, 1024)
        assert any("ignored" in warning for warning in size.warnings)

    def test_explicit_size_rounded_to_multiple(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, resolution="1000x1000")
        assert size.width is not None and size.height is not None
        assert size.width % 16 == 0
        assert size.height % 16 == 0

    def test_explicit_size_out_of_aspect_range_fitted(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, resolution="3840x640")
        assert size.width is not None and size.height is not None
        assert size.width * size.height <= 8_294_400
        assert len(size.warnings) >= 1

    def test_flux_aspect_plus_tier(self) -> None:
        capability = get_capability("Together", "FLUX.2-pro")
        size = resolve_size(capability, aspect="16:9", resolution="2K")
        assert (size.width, size.height) == (2048, 1152)

    def test_flux_min_side_enforced(self) -> None:
        capability = get_capability("Together", "FLUX.2-pro")
        size = resolve_size(capability, aspect="21:9", resolution="1K")
        assert size.width is not None and size.height is not None
        assert min(size.width, size.height) >= 64

    def test_alibaba_default_size(self) -> None:
        capability = get_capability("Alibaba", "qwen-image-plus")
        size = resolve_size(capability)
        assert (size.width, size.height) == (1664, 928)

    def test_alibaba_aspect_plus_tier(self) -> None:
        capability = get_capability("Alibaba", "qwen-image-plus")
        size = resolve_size(capability, aspect="16:9", resolution="2K")
        assert size.width is not None and size.height is not None
        assert max(size.width, size.height) <= 2048
        assert size.width * size.height <= 4_194_304

    def test_default_size_override(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, default_size="1024x1536")
        assert (size.width, size.height) == (1024, 1536)


class TestResolveSizeTiers:
    def test_gemini_native_tier(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        size = resolve_size(capability, resolution="4K")
        assert size.tier == "4K"
        assert size.width is None

    def test_gemini_tier_with_aspect(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        size = resolve_size(capability, aspect="9:16", resolution="2K")
        assert size.tier == "2K"
        assert size.aspect == "9:16"

    def test_gemini_legacy_tier_downgrade(self) -> None:
        capability = get_capability("Gemini", "gemini-2.5-flash-image")
        size = resolve_size(capability, resolution="4K")
        assert size.tier == "1K"
        assert len(size.warnings) >= 1

    def test_gemini_default_from_registry(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        size = resolve_size(capability)
        assert size.tier == "1K"

    def test_gemini_default_downgraded_for_legacy(self) -> None:
        capability = get_capability("Gemini", "gemini-2.5-flash-image")
        size = resolve_size(capability, default_size="2K")
        assert size.tier == "1K"

    def test_grok_tiers_case_insensitive(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        size = resolve_size(capability, resolution="1.5k")
        assert size.tier == "1K"
        assert any("1.5K" in warning for warning in size.warnings)

    def test_grok_aspect_passthrough(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        size = resolve_size(capability, aspect="21:9", resolution="2k")
        assert size.tier == "2K"
        assert size.aspect == "21:9"

    def test_gemini_explicit_size_not_supported(self) -> None:
        capability = get_capability("Gemini", "gemini-3-pro-image")
        size = resolve_size(capability, resolution="1024x1024")
        assert size.width is None
        assert size.tier == "1K"
        assert any("not supported" in warning for warning in size.warnings)

    def test_auto_resolution_falls_back_to_default(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, resolution="auto")
        assert (size.width, size.height) == (1536, 1024)

    def test_invalid_resolution_falls_back_to_default(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        size = resolve_size(capability, resolution="banana")
        assert (size.width, size.height) == (1536, 1024)
        assert len(size.warnings) >= 1


class TestUnknownCapability:
    def test_resolve_size_passthrough(self) -> None:
        size = resolve_size(None, aspect="16:9", resolution="4K")
        assert size == ResolvedSize(
            warnings=("Unknown provider/model: per-call parameters ['4K', '16:9'] ignored",),
        )

    def test_resolve_size_passthrough_no_params(self) -> None:
        assert resolve_size(None).warnings == ()

    def test_resolve_image_params_passthrough(self) -> None:
        params = resolve_image_params("CustomOpenAI", "whatever-model", quality="high", resolution="2K")
        assert params.quality is None
        assert params.tier is None
        assert params.width is None
        assert params.height is None
        assert len(params.warnings) == 1


class TestResolveImageParams:
    def test_openai_full_combo(self) -> None:
        params = resolve_image_params("OpenAI", "gpt-image-2", quality="max", resolution="2K", aspect="16:9")
        assert params.quality == "high"
        assert (params.width, params.height) == (2048, 1152)
        assert any("downgraded" in warning for warning in params.warnings)

    def test_openai_edit_path_quality_supported(self) -> None:
        params = resolve_image_params("OpenAI", "gpt-image-2", quality="high")
        assert params.quality == "high"

    def test_gemini_quality_dropped(self) -> None:
        params = resolve_image_params("Gemini", "gemini-3-pro-image", quality="high", resolution="4K")
        assert params.quality is None
        assert params.tier == "4K"

    def test_unknown_no_params_no_warnings(self) -> None:
        params = resolve_image_params("CustomOpenAI", "unknown-model")
        assert params.warnings == ()

    def test_defaults_without_overrides(self) -> None:
        params = resolve_image_params("Alibaba", "qwen-image-plus")
        assert (params.width, params.height) == (1664, 928)
        assert params.warnings == ()

    def test_grok_defaults(self) -> None:
        params = resolve_image_params("Grok", "grok-imagine-image-quality")
        assert params.tier == "1K"
        assert params.aspect == "16:9"

    def test_zhipu_glm_defaults(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image")
        assert (params.width, params.height) == (1280, 1280)
        assert params.quality == "high"
        assert params.warnings == ()

    def test_zhipu_cogview_defaults(self) -> None:
        params = resolve_image_params("ZhipuAI", "cogview-4-250304")
        assert (params.width, params.height) == (1024, 1024)
        assert params.quality == "medium"
        assert params.warnings == ()

    def test_zhipu_glm_and_cogview_are_separate_families(self) -> None:
        glm = get_capability("ZhipuAI", "glm-image")
        cogview = get_capability("ZhipuAI", "cogview-4-250304")
        assert glm is not None and cogview is not None
        assert glm.family == "zhipu-glm-image"
        assert cogview.family == "zhipu-cogview-image"
        assert (glm.min_side, glm.max_side, glm.side_multiple, glm.max_pixels, glm.min_pixels) == (
            1024,
            2048,
            32,
            4_194_304,
            1_048_576,
        )
        assert (cogview.min_side, cogview.max_side, cogview.side_multiple, cogview.max_pixels, cogview.min_pixels) == (
            512,
            2048,
            16,
            2_097_152,
            262_144,
        )

    def test_zhipu_glm_accepts_2_pow_22_pixels(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="2048x2048")
        assert (params.width, params.height) == (2048, 2048)
        assert params.warnings == ()

    def test_zhipu_cogview_rejects_2_pow_22_pixels(self) -> None:
        params = resolve_image_params("ZhipuAI", "cogview-4-250304", resolution="2048x2048")
        assert params.width is not None and params.height is not None
        assert params.width * params.height <= 2_097_152
        assert any("fitted" in warning for warning in params.warnings)

    def test_zhipu_glm_explicit_size_rounded_to_multiple_of_32(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="1000x1000")
        assert params.width is not None and params.height is not None
        assert params.width % 32 == 0
        assert params.height % 32 == 0
        assert any("rounded" in warning for warning in params.warnings)

    def test_zhipu_explicit_size_validated(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="1024x1024")
        assert (params.width, params.height) == (1024, 1024)
        assert params.warnings == ()

    def test_zhipu_explicit_size_rounded_to_multiple(self) -> None:
        params = resolve_image_params("ZhipuAI", "cogview-4-250304", resolution="1000x1000")
        assert params.width is not None and params.height is not None
        assert params.width % 16 == 0
        assert params.height % 16 == 0
        assert any("rounded" in warning for warning in params.warnings)

    def test_zhipu_explicit_size_fitted_into_window(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="4000x4000")
        assert params.width is not None and params.height is not None
        assert params.width <= 2048 and params.height <= 2048
        assert params.width * params.height <= 4_194_304
        assert any("fitted" in warning for warning in params.warnings)

    def test_zhipu_explicit_size_scaled_up_to_minimum(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="400x400")
        assert params.width is not None and params.height is not None
        assert params.width >= 1024 and params.height >= 1024
        assert params.width % 32 == 0
        assert params.height % 32 == 0
        assert any("fitted" in warning for warning in params.warnings)

    def test_zhipu_tier_not_supported(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", resolution="2K")
        assert params.width is None
        assert any("2K" in warning for warning in params.warnings)

    def test_zhipu_glm_quality_hd_only(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", quality="high")
        assert params.quality == "high"
        assert params.warnings == ()

    def test_zhipu_glm_never_receives_standard(self) -> None:
        params = resolve_image_params("ZhipuAI", "glm-image", quality="medium")
        assert params.quality is None
        assert any("quality" in warning.lower() for warning in params.warnings)

    def test_zhipu_cogview_quality_levels(self) -> None:
        medium = resolve_image_params("ZhipuAI", "cogview-4-250304", quality="medium")
        high = resolve_image_params("ZhipuAI", "cogview-4-250304", quality="high")
        assert medium.quality == "medium"
        assert high.quality == "high"
        assert medium.warnings == () and high.warnings == ()

    def test_minimax_defaults(self) -> None:
        params = resolve_image_params("Minimax", "image-01")
        assert params.aspect == "16:9"
        assert params.tier is None
        assert params.quality is None
        assert params.warnings == ()

    def test_minimax_aspect_passthrough(self) -> None:
        params = resolve_image_params("Minimax", "image-01", aspect="21:9")
        assert params.aspect == "21:9"
        assert params.warnings == ()

    def test_minimax_aspect_closest(self) -> None:
        params = resolve_image_params("Minimax", "image-01", aspect="5:4")
        assert params.aspect != "5:4"
        assert any("closest" in warning for warning in params.warnings)

    def test_minimax_explicit_size_resolved(self) -> None:
        params = resolve_image_params("Minimax", "image-01", resolution="1024x768")
        assert (params.width, params.height) == (1024, 768)
        assert params.warnings == ()

    def test_minimax_explicit_size_wins_over_aspect(self) -> None:
        params = resolve_image_params("Minimax", "image-01", resolution="1024x768", aspect="21:9")
        assert (params.width, params.height) == (1024, 768)
        assert any("ignored" in warning for warning in params.warnings)

    def test_minimax_explicit_size_rounded_to_multiple_of_8(self) -> None:
        params = resolve_image_params("Minimax", "image-01", resolution="1002x1002")
        assert params.width is not None and params.height is not None
        assert params.width % 8 == 0
        assert params.height % 8 == 0
        assert any("rounded" in warning for warning in params.warnings)

    def test_minimax_explicit_size_sides_bounded(self) -> None:
        params = resolve_image_params("Minimax", "image-01", resolution="4096x4096")
        assert params.width is not None and params.height is not None
        assert params.width <= 2048 and params.height <= 2048
        assert any("fitted" in warning for warning in params.warnings)

    def test_minimax_tier_and_quality_ignored(self) -> None:
        params = resolve_image_params("Minimax", "image-01", quality="high", resolution="2K")
        assert params.quality is None
        assert params.tier is None
        assert params.aspect == "16:9"
        assert len(params.warnings) == 2

    def test_minimax_h3_registry_entry(self) -> None:
        capability = get_capability("Minimax", "MiniMax-H3-Image")
        assert capability is not None
        assert capability.family == "minimax-h3-image"
        assert capability.min_pixels == 655_360
        assert capability.max_pixels == 20_000_000
        assert capability.resolution_tiers == ("1K", "2K", "4K")
        assert capability.aspect_range == (1 / 3, 3.0)

    def test_minimax_h3_highspeed_matches_same_family(self) -> None:
        capability = get_capability("Minimax", "MiniMax-H3-Image-Highspeed")
        assert capability is not None
        assert capability.family == "minimax-h3-image"

    def test_minimax_h3_tier_respects_area_window(self) -> None:
        params = resolve_image_params("Minimax", "MiniMax-H3-Image", resolution="4K", aspect="16:9")
        assert params.width is not None and params.height is not None
        assert 655_360 <= params.width * params.height <= 20_000_000

    def test_minimax_h3_registry_does_not_shadow_video_model(self) -> None:
        assert get_capability("Minimax", "MiniMax-H3") is None

    def test_alibaba_tier_with_portrait_aspect_scaled_to_max_side(self) -> None:
        params = resolve_image_params("Alibaba", "qwen-image-plus", resolution="2K", aspect="9:16")
        assert params.width is not None and params.height is not None
        assert params.width <= 2048 and params.height <= 2048
        assert params.width < params.height
        assert params.width * params.height <= 4_194_304
        assert any("scaled" in warning for warning in params.warnings)


class TestImageCapabilityHelpers:
    def test_supports_tier_case_insensitive(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        assert capability is not None
        assert capability.supports_tier("2k")
        assert not capability.supports_tier("4K")

    def test_supports_aspect(self) -> None:
        capability = get_capability("Grok", "grok-imagine-image-quality")
        assert capability is not None
        assert capability.supports_aspect("21:9")
        assert not capability.supports_aspect("5:1")

    def test_supports_aspect_none_enum(self) -> None:
        capability = get_capability("Together", "FLUX.2-pro")
        assert capability is not None
        assert not capability.supports_aspect("1:1")

    def test_accepts_quality_rejects_garbage(self) -> None:
        capability = get_capability("OpenAI", "gpt-image-2")
        assert capability is not None
        assert not capability.accepts_quality("ultra")

    def test_default_tier_used_when_nothing_given(self) -> None:
        capability = ImageCapability(family="test", resolution_tiers=("1K",), default_tier="1K")
        size = resolve_size(capability)
        assert size.tier == "1K"

    def test_resolution_dataclass_defaults(self) -> None:
        parsed = Resolution(raw="2K", tier="2K")
        assert parsed.width is None
        assert parsed.auto is False

    def test_quality_level_values(self) -> None:
        assert {level.value for level in QualityLevel} == {"auto", "low", "medium", "high", "xhigh", "max"}
