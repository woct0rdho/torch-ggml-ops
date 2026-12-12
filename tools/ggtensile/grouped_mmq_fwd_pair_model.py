"""Strict identities for paired grouped forward paths."""

from dataclasses import dataclass
from enum import Enum


class GroupedPairRouteOwnership(str, Enum):
    SerialRoutes = "SerialRoutes"
    DeviceRowTasks = "DeviceRowTasks"


@dataclass(frozen=True)
class GroupedForwardPairProblem:
    """One exact two-projection aggregate routed problem."""

    quant_data_type: str
    aggregate_rows: int
    out_features: int
    in_features: int
    physical_experts: int
    max_route_entries: int
    projection_count: int
