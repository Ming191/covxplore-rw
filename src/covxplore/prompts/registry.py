"""Reasoning techniques available to generation experiments."""

from covxplore.prompts.config import ReasoningTechnique

VARIANTS: dict[str, ReasoningTechnique] = {
    technique.value: technique for technique in ReasoningTechnique
}
_ALIASES = {
    "path-guide": ReasoningTechnique.PATH_GUIDED,
    "path-guided": ReasoningTechnique.PATH_GUIDED,
    "path_guide": ReasoningTechnique.PATH_GUIDED,
}

# Treatments that are implemented and therefore used as experiment defaults.
# MI_STEERED stays a valid ReasoningTechnique for compatibility but is not
# implemented, so it must never appear in the default variant matrix.
_DEFAULT_TECHNIQUES = (
    ReasoningTechnique.NONE,
    ReasoningTechnique.COT,
    ReasoningTechnique.PATH_GUIDED,
)


def get_variant(name: str) -> ReasoningTechnique:
    normalized = name.strip().lower().replace("-", "_")
    try:
        return VARIANTS[normalized]
    except KeyError:
        if name.strip().lower() in _ALIASES:
            return _ALIASES[name.strip().lower()]
        raise KeyError(
            f"Unknown reasoning technique {name!r}. Available: {', '.join(VARIANTS)}"
        ) from None


def get_reasoning_variants() -> list[str]:
    """Return the implemented treatments used as experiment defaults.

    Unimplemented techniques (currently MI_STEERED) remain valid enum values
    for compatibility but are excluded from the default matrix.
    """
    return [technique.value for technique in _DEFAULT_TECHNIQUES]
