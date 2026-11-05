"""Reasoning techniques available to generation experiments."""

from covxplore.prompts.config import ReasoningTechnique

VARIANTS: dict[str, ReasoningTechnique] = {
    technique.value: technique for technique in ReasoningTechnique
}


def get_variant(name: str) -> ReasoningTechnique:
    normalized = name.strip().lower().replace("-", "_")
    try:
        return VARIANTS[normalized]
    except KeyError:
        raise KeyError(
            f"Unknown reasoning technique {name!r}. Available: {', '.join(VARIANTS)}"
        ) from None


def get_reasoning_variants() -> list[str]:
    """Return the available reasoning techniques for generation experiments."""
    return [technique.value for technique in ReasoningTechnique]
