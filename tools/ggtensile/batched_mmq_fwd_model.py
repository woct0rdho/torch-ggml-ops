"""Strict identities for the batched Q8_0 forward experiment."""

from dataclasses import dataclass

from tools.quant_formats import GGTENSILE_FORWARD_FORMATS


@dataclass(frozen=True)
class BatchedForwardProblem:
    """One exact batched problem, including its non-routed group axis."""

    quant_data_type: str
    tokens: int
    out_features: int
    in_features: int
    groups: int

    @property
    def packed_row_bytes(self) -> int:
        quant = GGTENSILE_FORWARD_FORMATS[self.quant_data_type]
        assert self.in_features % quant.block_values == 0
        return self.in_features // quant.block_values * quant.block_bytes

    @property
    def bytes_per_group(self) -> int:
        return self.out_features * self.packed_row_bytes

    @property
    def total_activation_rows(self) -> int:
        return self.tokens * self.groups
