"""Capability registry and normalization layer for per-call image-generation parameters.

The registry describes, per provider/model family, which quality levels, resolution
tiers, aspect ratios and explicit pixel sizes the upstream API accepts, plus which
global ``gpt_settings`` field holds the provider's default size. Normalization
helpers convert tool-level enums (quality, resolution tier or explicit WxH, aspect
ratio) into provider-native values with graceful degradation: unsupported
combinations fall back to the closest supported value and are reported as warnings
instead of raising, so a bad per-call parameter can never fail a generation.

Providers and models that are not present in the registry resolve to ``None``:
callers must treat that as a passthrough signal, ignore all per-call parameters and
keep the global behavior (logging the warning returned by the helpers is up to the
caller).
"""

import re
from dataclasses import dataclass, field
from enum import Enum

GEMINI_ASPECTS_BASE = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
GEMINI_ASPECTS_EXTENDED = GEMINI_ASPECTS_BASE + ("1:4", "4:1", "1:8", "8:1")
# Live xAI docs (docs.grok.com, Nov 2026): the aspect_ratio enum for image
# generation. "auto" is a valid API value but not a tool-level ratio, so it is
# not listed; omitting the parameter lets the model pick.
GROK_ASPECTS = (
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "9:16",
    "16:9",
    "1:2",
    "2:1",
    "9:19.5",
    "19.5:9",
    "9:20",
    "20:9",
    "21:9",
    "5:2",
)
GPT_IMAGE_PRESETS = ((1024, 1024), (1536, 1024), (1024, 1536))

TIER_LONG_SIDES = {"512px": 512, "1K": 1024, "1.5K": 1536, "2K": 2048, "4K": 4096}

OPENAI_MAX_SIDE = 3840
OPENAI_MIN_PIXELS = 655_360
OPENAI_MAX_PIXELS = 8_294_400
SEEDREAM_MAX_SIDE = 4096
FLUX_MIN_SIDE = 64
FLUX_MAX_PIXELS = 4_194_304
ALIBABA_MIN_SIDE = 512
ALIBABA_MAX_SIDE = 2048
ALIBABA_MAX_PIXELS = 4_194_304
GROK_MAX_SIDE = 2048
# Zhipu GLM-Image size window (z.ai image generation API reference, Dec 2026):
# each side 1024-2048px, divisible by 32, total pixels <= 2^22.
GLM_IMAGE_MIN_SIDE = 1024
GLM_IMAGE_MAX_SIDE = 2048
GLM_IMAGE_SIDE_MULTIPLE = 32
GLM_IMAGE_MAX_PIXELS = 4_194_304  # 2^22
GLM_IMAGE_MIN_PIXELS = 1_048_576  # 1024*1024: the smallest pair allowed by the side window
GLM_IMAGE_DEFAULT_SIZE = "1280x1280"
# Zhipu CogView-4 size window (same API reference): each side 512-2048px,
# divisible by 16, total pixels <= 2^21.
COGVIEW_MIN_SIDE = 512
COGVIEW_MAX_SIDE = 2048
COGVIEW_SIDE_MULTIPLE = 16
COGVIEW_MAX_PIXELS = 2_097_152  # 2^21
COGVIEW_MIN_PIXELS = 262_144  # 512*512: the smallest pair allowed by the side window
COGVIEW_DEFAULT_SIZE = "1024x1024"
# Fallback size for ZhipuAI models outside both families; valid for both windows.
ZHIPU_DEFAULT_IMAGE_SIZE = COGVIEW_DEFAULT_SIZE
# MiniMax image-01 aspect enum per the launch announcement (16:9, 4:3, 3:2, 2:3,
# 3:4, 9:16, 21:9) plus the ubiquitous 1:1.
MINIMAX_IMAGE_ASPECTS = ("1:1", "3:2", "2:3", "3:4", "4:3", "9:16", "16:9", "21:9")
MINIMAX_DEFAULT_IMAGE_ASPECT = "16:9"
# MiniMax image-01 explicit width/height window (MiniMax image generation API
# reference, Dec 2026): each side 512-2048px, divisible by 8, width and height
# only effective together. No total-pixel cap is documented beyond the side
# bounds; 2048*2048 is the safe implied ceiling.
MINIMAX_MIN_SIDE = 512
MINIMAX_MAX_SIDE = 2048
MINIMAX_SIDE_MULTIPLE = 8
MINIMAX_MAX_PIXELS = 4_194_304
MINIMAX_MIN_PIXELS = 262_144  # 512*512: the smallest pair allowed by the side window
# MiniMax-H3-Image area window (MiniMax H3 image generation API reference,
# Dec 2026): total pixels 655,360 - 20,000,000, aspect ratio 1:3 - 3:1, area
# tiers 1K/2K/4K targeting 1024^2/2048^2/4096^2.
MINIMAX_H3_MIN_PIXELS = 655_360
MINIMAX_H3_MAX_PIXELS = 20_000_000

DEFAULT_ASPECT_FIELD = "image_aspect_ratio"

_QUALITY_ALIASES = {"standard": "medium", "hd": "high"}
_QUALITY_DOWNGRADE = {"max": "xhigh", "xhigh": "high", "high": "medium", "medium": "low", "low": "auto"}

_TIER_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*k$", re.IGNORECASE)
_PX_RE = re.compile(r"^(\d+)\s*px$", re.IGNORECASE)
_PAIR_RE = re.compile(r"^(\d+)\s*[x×*]\s*(\d+)$", re.IGNORECASE)
_ASPECT_RE = re.compile(r"^(\d+)\s*:\s*(\d+)$")


class QualityLevel(str, Enum):
    """Normalized quality levels accepted at the tool layer."""

    AUTO = "auto"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


@dataclass(frozen=True)
class Resolution:
    """Parsed resolution value: a tier label, an explicit pixel pair or ``auto``."""

    raw: str
    tier: str | None = None
    width: int | None = None
    height: int | None = None
    auto: bool = False


# A capability is a flat frozen record of per-family limits; grouping the fields
# into nested configs would obscure the one-to-one mapping onto registry entries.
# pylint: disable-next=too-many-instance-attributes
@dataclass(frozen=True)
class ImageCapability:
    """What one provider/model family accepts for quality, size and aspect."""

    family: str
    quality_levels: frozenset[QualityLevel] = frozenset()
    default_quality: QualityLevel | None = None
    resolution_tiers: tuple[str, ...] = ()
    default_tier: str | None = None
    default_size_field: str | None = None
    default_size: str | None = None
    aspect_ratios: tuple[str, ...] | None = None
    default_aspect: str = "16:9"
    aspect_range: tuple[float, float] | None = None
    max_side: int | None = None
    min_side: int | None = None
    max_pixels: int | None = None
    min_pixels: int | None = None
    side_multiple: int = 1
    combines_aspect_and_tier: bool = False
    accepts_explicit_size: bool = False
    presets: tuple[tuple[int, int], ...] = ()

    def supports_tier(self, tier: str) -> bool:
        """Check whether a resolution tier label is natively supported.

        Args:
            tier: Tier label such as ``"2K"``; comparison is case-insensitive.

        Returns:
            True if the tier is in the family's supported tiers.
        """
        return self.canonical_tier(tier) in self.resolution_tiers

    def supports_aspect(self, aspect: str) -> bool:
        """Check whether an aspect-ratio string is in the family's enum.

        Args:
            aspect: Aspect string such as ``"16:9"``.

        Returns:
            True if the exact string is listed in the family's aspect enum.
        """
        if self.aspect_ratios is None:
            return False
        return aspect in self.aspect_ratios

    def accepts_quality(self, quality: str) -> bool:
        """Check whether a quality level is natively supported.

        Args:
            quality: Quality level such as ``"high"``; comparison is case-insensitive.

        Returns:
            True if the quality level is in the family's supported set.
        """
        try:
            return QualityLevel(quality.lower()) in self.quality_levels
        except ValueError:
            return False

    def canonical_tier(self, tier: str) -> str:
        """Normalize a tier label to the canonical form used in the registry.

        Args:
            tier: Raw tier label such as ``"2k"`` or ``"512PX"``.

        Returns:
            Canonical label such as ``"2K"`` or ``"512px"``.
        """
        stripped = tier.strip()
        if stripped.lower().endswith("px"):
            return f"{int(stripped.lower().removesuffix('px'))}px"
        return stripped.upper()


@dataclass(frozen=True)
class ResolvedSize:
    """Provider-ready size output of :func:`resolve_size`.

    Exactly one of (``tier``) or (``width``, ``height``) is populated for known
    capabilities; all fields are ``None`` when the caller should not send any size
    parameter. ``warnings`` carries degradation notes for the caller to log.
    """

    tier: str | None = None
    width: int | None = None
    height: int | None = None
    aspect: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImageParams:
    """Fully normalized per-call image parameters for one provider/model pair."""

    quality: str | None = None
    aspect: str | None = None
    tier: str | None = None
    width: int | None = None
    height: int | None = None
    warnings: tuple[str, ...] = field(default=())


def parse_resolution(raw: str) -> Resolution:
    """Parse a resolution string in any of the supported formats.

    Accepts tier labels (``"2K"``, ``"1k"``, ``"1.5k"``, ``"512px"``), explicit
    pixel pairs (``"1536x1024"``, ``"1664*928"``, ``"2048×1152"``) and the literal
    ``"auto"``. This is the single parser for both tool-level values and the
    heterogeneous global config strings.

    Args:
        raw: Resolution string to parse.

    Returns:
        A :class:`Resolution` with either ``tier`` or ``width``/``height`` set.

    Raises:
        ValueError: If the string does not match any supported format.
    """
    text = raw.strip()
    if text.lower() == "auto":
        return Resolution(raw=text, auto=True)
    pair_match = _PAIR_RE.match(text)
    if pair_match:
        width, height = int(pair_match.group(1)), int(pair_match.group(2))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid resolution dimensions: {raw!r}")
        return Resolution(raw=text, width=width, height=height)
    px_match = _PX_RE.match(text)
    if px_match:
        px = int(px_match.group(1))
        tier = f"{px}px"
        if tier not in TIER_LONG_SIDES:
            raise ValueError(f"Unsupported pixel tier: {raw!r}")
        return Resolution(raw=text, tier=tier)
    tier_match = _TIER_RE.match(text)
    if tier_match:
        value = float(tier_match.group(1))
        canonical = f"{value:g}K"
        if canonical not in TIER_LONG_SIDES:
            raise ValueError(f"Unsupported resolution tier: {raw!r}")
        return Resolution(raw=text, tier=canonical)
    raise ValueError(f"Unparseable resolution string: {raw!r}")


def _downgrade_tier(tier: str, capability: ImageCapability) -> str | None:
    """Pick the closest supported tier not exceeding the requested one.

    Args:
        tier: Requested canonical tier label.
        capability: Capability of the target family.

    Returns:
        The best supported tier label, or the smallest supported tier when the
        request is below every supported tier, or ``None`` when no tiers exist.
    """
    requested = TIER_LONG_SIDES.get(tier)
    supported = sorted(
        ((TIER_LONG_SIDES[t], t) for t in capability.resolution_tiers if t in TIER_LONG_SIDES),
    )
    if not supported:
        return None
    if requested is None:
        return supported[0][1]
    fitting = [label for long_side, label in supported if long_side <= requested]
    return fitting[-1] if fitting else supported[0][1]


def _clamp_to_multiple(value: int, multiple: int) -> int:
    """Round a value to the nearest multiple.

    Args:
        value: Value to round.
        multiple: Required multiple (1 disables rounding).

    Returns:
        The nearest multiple of ``multiple``.
    """
    if multiple <= 1:
        return value
    return max(multiple, round(value / multiple) * multiple)


def _fit_pixels(
    width: int,
    height: int,
    multiple: int,
    min_pixels: int | None,
    max_pixels: int | None,
) -> tuple[int, int]:
    """Scale a pixel pair into the allowed total-pixel window, keeping the aspect.

    Args:
        width: Candidate width.
        height: Candidate height.
        multiple: Side multiple to re-round to after scaling.
        min_pixels: Minimum total pixels, if any.
        max_pixels: Maximum total pixels, if any.

    Returns:
        A (width, height) pair within the pixel window.
    """
    pixels = width * height
    if max_pixels is not None and pixels > max_pixels:
        scale = (max_pixels / pixels) ** 0.5
        width = _clamp_to_multiple(int(width * scale), multiple)
        height = _clamp_to_multiple(int(height * scale), multiple)
        pixels = width * height
    if min_pixels is not None and pixels < min_pixels:
        scale = (min_pixels / pixels) ** 0.5
        width = _clamp_to_multiple(int(width * scale) + multiple - 1, multiple)
        height = _clamp_to_multiple(int(height * scale) + multiple - 1, multiple)
        pixels = width * height
    return width, height


def _parse_aspect_ratio(aspect: str) -> float | None:
    """Convert an aspect string into a width/height ratio.

    Args:
        aspect: Aspect string such as ``"16:9"``.

    Returns:
        The ratio, or ``None`` when the string is malformed.
    """
    match = _ASPECT_RE.match(aspect.strip())
    if not match:
        return None
    w, h = int(match.group(1)), int(match.group(2))
    if w <= 0 or h <= 0:
        return None
    return w / h


def _canonical_aspect_from_ratio(ratio: float) -> str:
    """Render a (possibly clamped) ratio as a small canonical ``"w:h"`` string.

    Args:
        ratio: Width/height ratio.

    Returns:
        A canonical aspect string using the smallest denominator up to 32 that
        stays within 2% of the ratio.
    """
    best = (ratio, 1)
    for denominator in range(1, 33):
        numerator = denominator * ratio
        if abs(numerator - round(numerator)) / ratio <= 0.02:
            best = (round(numerator), denominator)
            break
    return f"{best[0]}:{best[1]}"


def normalize_quality(
    quality: str | None,
    capability: ImageCapability | None,
) -> tuple[str | None, tuple[str, ...]]:
    """Normalize a requested quality level against a capability.

    Known aliases from the legacy global config (``"standard"``, ``"hd"``) are
    mapped first. Unsupported levels degrade along the chain
    ``max -> xhigh -> high -> medium -> low -> auto``. Families without any
    quality support yield ``None``.

    Args:
        quality: Requested quality level, or ``None`` for the family default.
        capability: Target capability, or ``None`` for an unknown provider/model.

    Returns:
        A tuple of the effective quality level (or ``None`` when it must not be
        sent) and warnings for the caller to log.
    """
    if capability is None:
        if quality is None:
            return None, ()
        return None, (f"Unknown provider/model: per-call quality {quality!r} ignored",)
    if quality is None:
        return (capability.default_quality.value if capability.default_quality else None), ()
    requested = _QUALITY_ALIASES.get(quality.strip().lower(), quality.strip().lower())
    candidate: str | None = requested
    while candidate is not None:
        if capability.accepts_quality(candidate):
            effective = candidate
            break
        candidate = _QUALITY_DOWNGRADE.get(candidate)
    else:
        return None, (f"Quality {quality!r} is not supported by {capability.family}; ignored",)
    warnings: tuple[str, ...] = ()
    if effective != requested:
        warnings = (f"Quality {quality!r} is not supported by {capability.family}; downgraded to {effective!r}",)
    return effective, warnings


def normalize_aspect(
    aspect: str | None,
    capability: ImageCapability | None,
) -> tuple[str | None, tuple[str, ...]]:
    """Normalize a requested aspect ratio against a capability.

    For families with a discrete aspect enum, an unsupported ratio is replaced by
    the numerically closest supported value. For families with a continuous aspect
    range (WxH-only providers), an out-of-range ratio is clamped to the nearest
    bound.

    Args:
        aspect: Requested aspect string such as ``"4:3"``, or ``None`` for the
            family default.
        capability: Target capability, or ``None`` for an unknown provider/model.

    Returns:
        A tuple of the effective aspect string (or ``None`` when no aspect should
        be sent) and warnings for the caller to log.
    """
    if capability is None:
        warning = () if aspect is None else (f"Unknown provider/model: per-call aspect {aspect!r} ignored",)
        return None, warning
    if aspect is None:
        return capability.default_aspect, ()
    ratio = _parse_aspect_ratio(aspect)
    if ratio is None:
        return capability.default_aspect, (f"Malformed aspect {aspect!r}; using default {capability.default_aspect!r}",)
    if capability.aspect_ratios is not None:
        supported = capability.supports_aspect(aspect.strip())
    else:
        low, high = capability.aspect_range or (0.0, float("inf"))
        supported = low <= ratio <= high
    if supported:
        return aspect.strip(), ()
    if capability.aspect_ratios is not None:
        best = min(
            capability.aspect_ratios,
            key=lambda candidate: abs((_parse_aspect_ratio(candidate) or 1.0) - ratio) / ratio,
        )
        return best, (f"Aspect {aspect!r} is not supported by {capability.family}; using closest {best!r}",)
    clamped = min(max(ratio, low), high)
    canonical = _canonical_aspect_from_ratio(clamped)
    return canonical, (f"Aspect {aspect!r} is out of range for {capability.family}; clamped to {canonical!r}",)


def _side_bound_issues(
    capability: ImageCapability,
    width: int,
    height: int,
) -> list[str]:
    """Collect per-side bound violations for an explicit size.

    Args:
        capability: Target capability.
        width: Candidate width in pixels.
        height: Candidate height in pixels.

    Returns:
        Violation descriptions for the side multiple and the min/max sides.
    """
    issues: list[str] = []
    if capability.side_multiple > 1 and (width % capability.side_multiple or height % capability.side_multiple):
        issues.append(
            f"Sides must be multiples of {capability.side_multiple} for {capability.family}: {width}x{height}",
        )
    if capability.min_side is not None and min(width, height) < capability.min_side:
        issues.append(f"Side below minimum {capability.min_side}px for {capability.family}: {width}x{height}")
    if capability.max_side is not None and max(width, height) > capability.max_side:
        issues.append(f"Side above maximum {capability.max_side}px for {capability.family}: {width}x{height}")
    return issues


def _pixel_and_aspect_issues(
    capability: ImageCapability,
    width: int,
    height: int,
) -> list[str]:
    """Collect total-pixel and aspect-range violations for an explicit size.

    Args:
        capability: Target capability.
        width: Candidate width in pixels.
        height: Candidate height in pixels.

    Returns:
        Violation descriptions for the pixel budget and the aspect range.
    """
    issues: list[str] = []
    if capability.min_pixels is not None and width * height < capability.min_pixels:
        issues.append(f"Total pixels below minimum {capability.min_pixels} for {capability.family}: {width}x{height}")
    if capability.max_pixels is not None and width * height > capability.max_pixels:
        issues.append(f"Total pixels above maximum {capability.max_pixels} for {capability.family}: {width}x{height}")
    if capability.aspect_range is not None:
        ratio = width / height
        low, high = capability.aspect_range
        if not low <= ratio <= high:
            issues.append(
                f"Aspect {width}:{height} outside range {low:g}-{high:g} for {capability.family}",
            )
    return issues


def validate_size(
    capability: ImageCapability | None,
    width: int,
    height: int,
) -> tuple[str, ...]:
    """Validate an explicit pixel size against a capability.

    Args:
        capability: Target capability, or ``None`` for an unknown provider/model.
        width: Candidate width in pixels.
        height: Candidate height in pixels.

    Returns:
        A tuple of violation descriptions; empty when the size is acceptable.
    """
    if capability is None:
        return ("Unknown provider/model: size validation skipped",)
    if width <= 0 or height <= 0:
        return (f"Non-positive dimensions {width}x{height}",)
    issues = _side_bound_issues(capability, width, height)
    issues.extend(_pixel_and_aspect_issues(capability, width, height))
    return tuple(issues)


def _clamp_aspect_to_range(
    capability: ImageCapability,
    aspect: str,
    ratio: float,
    warnings: list[str],
) -> tuple[str, float]:
    """Clamp an aspect ratio into the family's continuous aspect range.

    Args:
        capability: Target capability.
        aspect: Effective aspect string.
        ratio: Numeric aspect ratio.
        warnings: Caller-owned warning list to extend.

    Returns:
        A (aspect, ratio) pair, canonicalized when a clamp was needed.
    """
    if capability.aspect_range is None:
        return aspect, ratio
    low, high = capability.aspect_range
    if low <= ratio <= high:
        return aspect, ratio
    clamped = min(max(ratio, low), high)
    canonical = _canonical_aspect_from_ratio(clamped)
    warnings.append(f"Aspect {aspect!r} out of range for {capability.family}; clamped to {canonical!r}")
    return canonical, clamped


def _scale_sides_to_max(
    capability: ImageCapability,
    long_side: int,
    short_side: int,
    warnings: list[str],
) -> tuple[int, int]:
    """Scale both sides down together when the derived short side exceeds the cap.

    Args:
        capability: Target capability.
        long_side: Long side in pixels.
        short_side: Short side in pixels.
        warnings: Caller-owned warning list to extend.

    Returns:
        A (long_side, short_side) pair scaled to the family maximum.
    """
    if capability.max_side is None or max(long_side, short_side) <= capability.max_side:
        return long_side, short_side
    # The derived short side of a portrait ratio can exceed the family's
    # per-side maximum (e.g. 2K + 9:16 with a 2048px cap). Scale both sides
    # down together, keeping the ratio and the side multiple.
    scale = capability.max_side / max(long_side, short_side)
    scaled_long = _clamp_to_multiple(int(long_side * scale), capability.side_multiple)
    scaled_short = _clamp_to_multiple(int(short_side * scale), capability.side_multiple)
    warnings.append(
        f"Sides {long_side}x{short_side} exceed max side {capability.max_side}px"
        f" for {capability.family}; scaled to {scaled_long}x{scaled_short}",
    )
    return scaled_long, scaled_short


def _combine_aspect_and_tier(
    capability: ImageCapability,
    aspect: str,
    tier: str,
) -> tuple[int, int, tuple[str, ...]]:
    """Resolve an aspect ratio and a resolution tier into explicit pixel sides.

    Provider presets are preferred when one matches both the tier's long side and
    the requested aspect; otherwise the long side comes from the tier (capped by
    the family maximum) and the short side is derived from the ratio and rounded
    to the family's side multiple. The result is fitted into the family's
    total-pixel window.

    Args:
        capability: Target capability.
        aspect: Effective aspect string.
        tier: Canonical tier label.

    Returns:
        A (width, height, warnings) triple.
    """
    warnings: list[str] = []
    ratio = _parse_aspect_ratio(aspect) or 1.0
    aspect, ratio = _clamp_aspect_to_range(capability, aspect, ratio, warnings)
    long_side = TIER_LONG_SIDES.get(tier, 2048)
    if capability.max_side is not None and long_side > capability.max_side:
        warnings.append(
            f"Tier {tier} exceeds max side {capability.max_side}px for {capability.family}; clamped",
        )
        long_side = capability.max_side
    long_side = _clamp_to_multiple(long_side, capability.side_multiple)
    preset_long_limit = max(
        (max(preset_width, preset_height) for preset_width, preset_height in capability.presets),
        default=0,
    )
    if long_side <= preset_long_limit:
        for preset_width, preset_height in capability.presets:
            if abs((preset_width / preset_height) - ratio) / ratio <= 0.02:
                return preset_width, preset_height, tuple(warnings)
    short_side = _clamp_to_multiple(round(long_side / ratio), capability.side_multiple)
    if capability.min_side is not None:
        short_side = max(short_side, capability.min_side)
    long_side, short_side = _scale_sides_to_max(capability, long_side, short_side, warnings)
    width, height = _fit_pixels(
        long_side,
        short_side,
        capability.side_multiple,
        capability.min_pixels,
        capability.max_pixels,
    )
    if abs((width / height) - ratio) / ratio > 0.02:
        warnings.append(
            f"Aspect {aspect!r} at tier {tier} is not exactly representable; using {width}x{height}",
        )
    return width, height, tuple(warnings)


def _parse_call_resolution(
    value: str | None,
    label: str,
    warnings: list[str],
) -> Resolution | None:
    """Parse a resolution string, recording a warning and returning ``None`` on failure.

    Args:
        value: Resolution string (tier or ``WIDTHxHEIGHT``), or ``None``.
        label: Human-readable parameter name used in the warning message.
        warnings: Caller-owned warning list to extend.

    Returns:
        A parsed :class:`Resolution`, or ``None`` when the value is absent,
        malformed or the ``auto`` sentinel.
    """
    if value is None:
        return None
    try:
        parsed = parse_resolution(value)
    except ValueError as error:
        warnings.append(f"Invalid {label} {value!r}: {error}")
        return None
    if parsed.auto:
        return None
    return parsed


def _fit_explicit_size(
    capability: ImageCapability,
    width: int,
    height: int,
    warnings: list[str],
) -> tuple[int, int]:
    """Round and fit an explicit size into the family's geometric window.

    Args:
        capability: Target capability.
        width: Candidate width in pixels.
        height: Candidate height in pixels.
        warnings: Caller-owned warning list to extend.

    Returns:
        The conformed (width, height) pair.
    """
    if capability.side_multiple > 1 and (width % capability.side_multiple or height % capability.side_multiple):
        new_width = _clamp_to_multiple(width, capability.side_multiple)
        new_height = _clamp_to_multiple(height, capability.side_multiple)
        warnings.append(f"Size {width}x{height} rounded to {new_width}x{new_height} for {capability.family}")
        width, height = new_width, new_height
    fitted_width, fitted_height = _fit_pixels(
        width,
        height,
        capability.side_multiple,
        capability.min_pixels,
        capability.max_pixels,
    )
    if (fitted_width, fitted_height) != (width, height):
        warnings.append(
            f"Size {width}x{height} fitted to {fitted_width}x{fitted_height} for {capability.family}",
        )
    return fitted_width, fitted_height


def _resolve_explicit_size(
    capability: ImageCapability,
    parsed: Resolution | None,
    aspect: str | None,
    warnings: list[str],
) -> ResolvedSize | None:
    """Resolve an explicit ``WIDTHxHEIGHT`` resolution against a capability.

    Args:
        capability: Target capability.
        parsed: Parsed per-call resolution, or ``None`` when absent.
        aspect: Requested aspect override, ignored (with a warning) when an
            explicit size wins.
        warnings: Caller-owned warning list to extend.

    Returns:
        A :class:`ResolvedSize`, or ``None`` when the request is not an explicit
        size or the family does not accept one.
    """
    if parsed is None or parsed.width is None or parsed.height is None:
        return None
    if aspect is not None:
        warnings.append(f"Explicit size {parsed.raw!r} wins; aspect {aspect!r} ignored")
    if not capability.accepts_explicit_size:
        warnings.append(f"Explicit size is not supported by {capability.family}; ignored")
        return None
    width, height = parsed.width, parsed.height
    if capability.aspect_range is not None:
        ratio = width / height
        low, high = capability.aspect_range
        if not low <= ratio <= high:
            warnings.append(
                f"Explicit size {parsed.raw!r} has aspect outside range {low:g}-{high:g} for {capability.family}",
            )
    width, height = _fit_explicit_size(capability, width, height, warnings)
    if capability.min_side is not None and min(width, height) < capability.min_side:
        warnings.append(
            f"Side below minimum {capability.min_side}px for {capability.family}: {width}x{height}",
        )
    if capability.max_side is not None and max(width, height) > capability.max_side:
        warnings.append(
            f"Side above maximum {capability.max_side}px for {capability.family}: {width}x{height}",
        )
    return ResolvedSize(width=width, height=height, warnings=tuple(warnings))


def _resolve_tier_size(
    capability: ImageCapability,
    parsed: Resolution | None,
    effective_aspect: str | None,
    warnings: list[str],
) -> ResolvedSize | None:
    """Resolve a tier resolution against a capability.

    Args:
        capability: Target capability.
        parsed: Parsed per-call resolution, or ``None`` when absent.
        effective_aspect: Aspect string produced by :func:`normalize_aspect`.
        warnings: Caller-owned warning list to extend.

    Returns:
        A :class:`ResolvedSize`, or ``None`` when the request carries no tier.
    """
    if parsed is None or parsed.tier is None:
        return None
    canonical = capability.canonical_tier(parsed.tier)
    if capability.combines_aspect_and_tier:
        tier = canonical if canonical in TIER_LONG_SIDES else _downgrade_tier(canonical, capability)
        if tier is None:
            tier = capability.default_tier
        if tier is None:
            warnings.append(f"Tier {parsed.tier!r} is not supported by {capability.family}; ignored")
            return ResolvedSize(aspect=effective_aspect, warnings=tuple(warnings))
        width, height, combine_warnings = _combine_aspect_and_tier(capability, effective_aspect or "1:1", tier)
        warnings.extend(combine_warnings)
        return ResolvedSize(width=width, height=height, aspect=effective_aspect, warnings=tuple(warnings))
    if not capability.supports_tier(canonical):
        fallback = _downgrade_tier(canonical, capability) or capability.default_tier
        if fallback is None or fallback == canonical:
            warnings.append(f"Tier {parsed.tier!r} is not supported by {capability.family}; ignored")
            return ResolvedSize(aspect=effective_aspect, warnings=tuple(warnings))
        warnings.append(
            f"Tier {canonical!r} is not supported by {capability.family}; downgraded to {fallback!r}",
        )
        tier = fallback
    else:
        tier = canonical
    return ResolvedSize(tier=tier, aspect=effective_aspect, warnings=tuple(warnings))


def _resolve_default_size(
    capability: ImageCapability,
    effective_aspect: str | None,
    warnings: list[str],
) -> ResolvedSize:
    """Fall back to the capability's default tier when no size was requested.

    Args:
        capability: Target capability.
        effective_aspect: Aspect string produced by :func:`normalize_aspect`.
        warnings: Caller-owned warning list to extend.

    Returns:
        A :class:`ResolvedSize` for the family default.
    """
    tier = capability.default_tier
    if tier and capability.resolution_tiers:
        if capability.combines_aspect_and_tier:
            width, height, combine_warnings = _combine_aspect_and_tier(
                capability,
                effective_aspect or "1:1",
                tier,
            )
            warnings.extend(combine_warnings)
            return ResolvedSize(width=width, height=height, aspect=effective_aspect, warnings=tuple(warnings))
        return ResolvedSize(tier=tier, aspect=effective_aspect, warnings=tuple(warnings))
    return ResolvedSize(aspect=effective_aspect, warnings=tuple(warnings))


def resolve_size(
    capability: ImageCapability | None,
    *,
    aspect: str | None = None,
    resolution: str | None = None,
    default_size: str | None = None,
) -> ResolvedSize:
    """Resolve per-call aspect/resolution values into provider-ready size data.

    Priority: an explicit ``WIDTHxHEIGHT`` wins over a tier, and a tier wins over
    the default global size string. When both an explicit size and an aspect are
    given, the aspect is ignored with a warning. Unsupported values degrade
    gracefully to the closest supported alternative; nothing raises for known
    capabilities. For unknown capabilities (``capability is None``) the result is a
    passthrough with all fields unset.

    Args:
        capability: Target capability, or ``None`` for an unknown provider/model.
        aspect: Per-call aspect override, or ``None``.
        resolution: Per-call resolution override (tier or WxH string), or ``None``.
        default_size: Runtime global size string overriding the registry default.

    Returns:
        A :class:`ResolvedSize` for the caller to translate into API parameters.
    """
    if capability is None:
        ignored = [p for p in (resolution, aspect) if p is not None]
        passthrough_warnings = (f"Unknown provider/model: per-call parameters {ignored} ignored",) if ignored else ()
        return ResolvedSize(warnings=passthrough_warnings)
    warnings: list[str] = []
    effective_aspect, aspect_warnings = normalize_aspect(aspect, capability)
    warnings.extend(aspect_warnings)
    parsed = _parse_call_resolution(resolution, "per-call resolution", warnings)
    if parsed is None:
        default_size = capability.default_size if default_size is None else default_size
        parsed = _parse_call_resolution(default_size, "default size", warnings)
    explicit = _resolve_explicit_size(capability, parsed, aspect, warnings)
    if explicit is not None:
        return explicit
    tiered = _resolve_tier_size(capability, parsed, effective_aspect, warnings)
    if tiered is not None:
        return tiered
    return _resolve_default_size(capability, effective_aspect, warnings)


# The keyword-only overrides mirror the generate_image tool parameters one to one;
# the six-argument form is the stable public entry point for all provider adapters.
# pylint: disable-next=too-many-arguments
def resolve_image_params(
    provider: str,
    model: str,
    *,
    quality: str | None = None,
    resolution: str | None = None,
    aspect: str | None = None,
    default_size: str | None = None,
) -> ImageParams:
    """Resolve all per-call image parameters for a provider/model pair.

    Single entry point for later tasks: looks up the capability, normalizes the
    quality and the size/aspect combination, and returns everything the provider
    adapter needs. For unknown providers/models every per-call value is dropped
    and only warnings are returned, preserving the pre-feature global behavior.

    Args:
        provider: Provider name (e.g. ``"OpenAI"``, ``"Gemini"``).
        model: Model name, with or without a ``"models/"`` prefix.
        quality: Per-call quality override, or ``None``.
        resolution: Per-call resolution override (tier or WxH string), or ``None``.
        aspect: Per-call aspect override, or ``None``.
        default_size: Runtime global size string overriding the registry default.

    Returns:
        An :class:`ImageParams` with normalized values and degradation warnings.
    """
    capability = get_capability(provider, model)
    if capability is None:
        given = [p for p in (quality, resolution, aspect) if p is not None]
        warnings = (
            (f"Unknown provider/model {provider}/{model}: per-call image parameters {given} ignored",) if given else ()
        )
        return ImageParams(warnings=warnings)
    effective_quality, quality_warnings = normalize_quality(quality, capability)
    size = resolve_size(capability, aspect=aspect, resolution=resolution, default_size=default_size)
    return ImageParams(
        quality=effective_quality,
        aspect=size.aspect,
        tier=size.tier,
        width=size.width,
        height=size.height,
        warnings=quality_warnings + size.warnings,
    )


def _family(
    family: str,
    model_pattern: str,
    provider: str | None,
    **kwargs: object,
) -> tuple[re.Pattern[str], str | None, ImageCapability]:
    """Build a registry entry from keyword arguments.

    Args:
        family: Family identifier used in warnings.
        model_pattern: Regex matched against the model name.
        provider: Provider name restriction, or ``None`` for any provider.
        **kwargs: :class:`ImageCapability` fields.

    Returns:
        A (pattern, provider, capability) registry tuple.
    """
    return re.compile(model_pattern, re.IGNORECASE), provider, ImageCapability(family=family, **kwargs)  # type: ignore[arg-type]


_REGISTRY: tuple[tuple[re.Pattern[str], str | None, ImageCapability], ...] = (
    _family(
        "gemini-3-pro-image",
        r"^gemini-3-pro-image",
        "Gemini",
        resolution_tiers=("1K", "2K", "4K"),
        default_tier="1K",
        default_size_field="image_size_nano_banana",
        default_size="1K",
        aspect_ratios=GEMINI_ASPECTS_BASE,
        max_side=4096,
    ),
    _family(
        "gemini-nano-banana-2.1",
        r"^gemini-nano-banana-2\.1",
        "Gemini",
        resolution_tiers=("1K", "2K", "4K"),
        default_tier="1K",
        default_size_field="image_size_nano_banana",
        default_size="1K",
        aspect_ratios=GEMINI_ASPECTS_EXTENDED,
        max_side=4096,
    ),
    _family(
        "gemini-3.1-flash-image",
        r"^gemini-3\.1-flash-image",
        "Gemini",
        resolution_tiers=("512px", "1K", "2K", "4K"),
        default_tier="1K",
        default_size_field="image_size_nano_banana",
        default_size="1K",
        aspect_ratios=GEMINI_ASPECTS_EXTENDED,
        max_side=4096,
    ),
    _family(
        "gemini-3.1-flash-lite-image",
        r"^gemini-3\.1-flash-lite-image",
        "Gemini",
        resolution_tiers=("1K",),
        default_tier="1K",
        default_size_field="image_size_nano_banana",
        default_size="1K",
        aspect_ratios=GEMINI_ASPECTS_EXTENDED,
        max_side=1024,
    ),
    _family(
        "gemini-2.5-flash-image",
        r"^gemini-2\.5-flash-image",
        "Gemini",
        resolution_tiers=("1K",),
        default_tier="1K",
        default_size_field="image_size_nano_banana",
        default_size="1K",
        aspect_ratios=GEMINI_ASPECTS_BASE,
        max_side=1024,
    ),
    _family(
        "gpt-image-2.5/2.6",
        r"^gpt-image-2\.[5-9]",
        "OpenAI",
        quality_levels=frozenset(
            {
                QualityLevel.AUTO,
                QualityLevel.LOW,
                QualityLevel.MEDIUM,
                QualityLevel.HIGH,
                QualityLevel.XHIGH,
                QualityLevel.MAX,
            },
        ),
        default_quality=QualityLevel.AUTO,
        default_size_field="image_size_openai",
        default_size="1536x1024",
        default_aspect="16:9",
        aspect_range=(1 / 3, 3.0),
        max_side=OPENAI_MAX_SIDE,
        min_pixels=OPENAI_MIN_PIXELS,
        max_pixels=OPENAI_MAX_PIXELS,
        side_multiple=16,
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
        presets=GPT_IMAGE_PRESETS,
    ),
    _family(
        "gpt-image-2",
        # The dated snapshot (e.g. gpt-image-2-2026-04-21) shares the base model's
        # capabilities: same presets, same quality ceiling (low/medium/high).
        r"^gpt-image-2(?:\.0)?(?:-\d{4}-\d{2}-\d{2})?$",
        "OpenAI",
        quality_levels=frozenset(
            {QualityLevel.AUTO, QualityLevel.LOW, QualityLevel.MEDIUM, QualityLevel.HIGH},
        ),
        default_quality=QualityLevel.AUTO,
        default_size_field="image_size_openai",
        default_size="1536x1024",
        default_aspect="16:9",
        aspect_range=(1 / 3, 3.0),
        max_side=OPENAI_MAX_SIDE,
        min_pixels=OPENAI_MIN_PIXELS,
        max_pixels=OPENAI_MAX_PIXELS,
        side_multiple=16,
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
        presets=GPT_IMAGE_PRESETS,
    ),
    _family(
        "seedream-4",
        r"^seedream-?4",
        None,
        resolution_tiers=("1K", "2K", "4K"),
        default_tier="2K",
        default_size="2K",
        max_side=SEEDREAM_MAX_SIDE,
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
    ),
    _family(
        "grok-imagine-2.0",
        # Only grok-imagine-image-2.0 accepts the quality parameter (live xAI
        # docs, Nov 2026); resolutions are 1k (default) and 2k. 1.5K was removed
        # from the live enum.
        r"^grok-imagine(?:-image)?-2\.0",
        "Grok",
        quality_levels=frozenset({QualityLevel.AUTO, QualityLevel.LOW, QualityLevel.MEDIUM}),
        default_quality=QualityLevel.AUTO,
        resolution_tiers=("1K", "2K"),
        default_tier="1K",
        aspect_ratios=GROK_ASPECTS,
        max_side=GROK_MAX_SIDE,
    ),
    _family(
        "grok-imagine",
        r"^grok-imagine",
        "Grok",
        resolution_tiers=("1K", "2K"),
        default_tier="1K",
        aspect_ratios=GROK_ASPECTS,
        max_side=GROK_MAX_SIDE,
    ),
    _family(
        "flux-2",
        r"^flux[.\-_ ]?2",
        None,
        default_size_field="image_size_openai",
        default_size="1536x1024",
        min_side=FLUX_MIN_SIDE,
        max_pixels=FLUX_MAX_PIXELS,
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
    ),
    _family(
        "alibaba-qwen-image",
        r"^(qwen-image|wan[0-9.]*-t2i)",
        "Alibaba",
        default_size_field="image_size_alibaba",
        default_size="1664*928",
        min_side=ALIBABA_MIN_SIDE,
        max_side=ALIBABA_MAX_SIDE,
        max_pixels=ALIBABA_MAX_PIXELS,
        aspect_range=(0.5, 2.0),
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
    ),
    _family(
        # Zhipu GLM-Image: sides 1024-2048 in steps of 32, up to 2^22 pixels.
        # The z.ai/bigmodel.cn reference states glm-image supports ONLY the hd
        # quality level, so the family carries no standard level.
        "zhipu-glm-image",
        r"^glm-image",
        "ZhipuAI",
        quality_levels=frozenset({QualityLevel.HIGH}),
        default_quality=QualityLevel.HIGH,
        default_size=GLM_IMAGE_DEFAULT_SIZE,
        min_side=GLM_IMAGE_MIN_SIDE,
        max_side=GLM_IMAGE_MAX_SIDE,
        max_pixels=GLM_IMAGE_MAX_PIXELS,
        min_pixels=GLM_IMAGE_MIN_PIXELS,
        side_multiple=GLM_IMAGE_SIDE_MULTIPLE,
        accepts_explicit_size=True,
    ),
    _family(
        # Zhipu CogView family (cogview-4, cogview-4-250304, cogview-3-flash):
        # sides 512-2048 in steps of 16, up to 2^21 pixels. Both documented
        # quality levels are supported; standard is the API default.
        "zhipu-cogview-image",
        r"^cogview",
        "ZhipuAI",
        quality_levels=frozenset({QualityLevel.MEDIUM, QualityLevel.HIGH}),
        default_quality=QualityLevel.MEDIUM,
        default_size=COGVIEW_DEFAULT_SIZE,
        min_side=COGVIEW_MIN_SIDE,
        max_side=COGVIEW_MAX_SIDE,
        max_pixels=COGVIEW_MAX_PIXELS,
        min_pixels=COGVIEW_MIN_PIXELS,
        side_multiple=COGVIEW_SIDE_MULTIPLE,
        accepts_explicit_size=True,
    ),
    _family(
        # MiniMax image-01: aspect enum plus explicit width/height (sides
        # 512-2048 in steps of 8). No resolution tiers and no quality parameter.
        "minimax-image",
        r"^image-01",
        "Minimax",
        aspect_ratios=MINIMAX_IMAGE_ASPECTS,
        default_aspect=MINIMAX_DEFAULT_IMAGE_ASPECT,
        min_side=MINIMAX_MIN_SIDE,
        max_side=MINIMAX_MAX_SIDE,
        max_pixels=MINIMAX_MAX_PIXELS,
        min_pixels=MINIMAX_MIN_PIXELS,
        side_multiple=MINIMAX_SIDE_MULTIPLE,
        accepts_explicit_size=True,
    ),
    _family(
        # Registry-only entry for the MiniMax-H3-Image / -Highspeed flagship
        # family served by /v1/images/generations. The endpoint is area-based
        # (total pixels 655,360 - 20,000,000, free-form aspect 1:3 - 3:1, area
        # tiers 1K/2K/4K), so per-side bounds do not apply: a 3:1 image at the
        # 20M-px ceiling has a ~7746px side. Tier resolution below approximates
        # the area tiers with the tier long side; the endpoint integration
        # itself is not wired into the provider yet.
        "minimax-h3-image",
        r"^minimax-h3-image",
        "Minimax",
        resolution_tiers=("1K", "2K", "4K"),
        default_tier="4K",
        default_size="4K",
        default_aspect="1:1",
        aspect_range=(1 / 3, 3.0),
        min_pixels=MINIMAX_H3_MIN_PIXELS,
        max_pixels=MINIMAX_H3_MAX_PIXELS,
        combines_aspect_and_tier=True,
        accepts_explicit_size=True,
    ),
)


def get_capability(provider: str, model: str) -> ImageCapability | None:
    """Look up the capability entry for a provider/model pair.

    Args:
        provider: Provider name (e.g. ``"OpenAI"``, ``"Gemini"``); case-insensitive.
        model: Model name; a leading ``"models/"`` prefix (Gemini style) is ignored.

    Returns:
        The matching :class:`ImageCapability`, or ``None`` when the pair is not in
        the registry (callers must then ignore per-call parameters and keep the
        global behavior, logging a warning).
    """
    name = model.strip().removeprefix("models/").strip()
    for pattern, restricted_provider, capability in _REGISTRY:
        if restricted_provider is not None and restricted_provider.lower() != provider.strip().lower():
            continue
        if pattern.search(name):
            return capability
    return None


TOOL_QUALITY_OPTIONS = tuple(quality.value for quality in QualityLevel)
TOOL_ASPECT_OPTIONS = tuple(sorted(set(GEMINI_ASPECTS_EXTENDED) | set(GROK_ASPECTS)))


@dataclass(frozen=True)
class ImageGenParams:
    """Raw per-call image parameters as requested at the tool layer.

    Values are tool-level and unnormalized: providers resolve them against their
    capability entry via :func:`resolve_image_params`. ``None`` fields mean "use
    the global default".
    """

    quality: str | None = None
    resolution: str | None = None
    aspect: str | None = None
