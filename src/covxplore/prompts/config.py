"""Reasoning treatment selected for one generation run."""

from enum import Enum


class ReasoningTechnique(str, Enum):
    NONE = "none"
    COT = "cot"
    PATH_GUIDED = "path_guided"

    __str__ = str.__str__
