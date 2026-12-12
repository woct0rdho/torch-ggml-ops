"""Shared typed policies for implemented GGTensile tuning mechanisms."""

from enum import Enum


class PipelineStage(str, Enum):
    SingleStage = "SingleStage"
    DoubleStage = "DoubleStage"


class LdsBuffering(str, Enum):
    Single = "Single"
    Double = "Double"


class LdsLayout(str, Enum):
    Canonical = "Canonical"
    PaddedRows = "PaddedRows"
