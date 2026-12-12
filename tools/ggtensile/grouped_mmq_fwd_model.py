"""Strict identities for isolated grouped MMQ forward kernels."""

from dataclasses import dataclass
from enum import Enum


class GroupedWeightStaging(str, Enum):
    GroupedDecodedWeightLds = "GroupedDecodedWeightLds"
    GroupedIQ2SFullWeightLds = "GroupedIQ2SFullWeightLds"


class GroupedActivationStaging(str, Enum):
    AggregateRowsTiled = "AggregateRowsTiled"
    AggregateRowsTiledLinear = "AggregateRowsTiledLinear"


@dataclass(frozen=True)
class GroupedForwardProblem:
    """One aggregate routed problem over the fixed packed expert bank."""

    quant_data_type: str
    aggregate_rows: int
    out_features: int
    in_features: int
    physical_experts: int
    max_route_entries: int
