import torch  # noqa: F401 Import torch before loading extension.

from . import _C  # noqa: F401 Register native operators before torch.ops use.
from .mmb_autograd import GroupedMMBPrepackedFunction, GroupedMMBPrepackedPairFunction
from .mmb_prepack import prepack_mmb_weight, unpack_mmb_weight
from .mmq_autograd import (
    FixedGroupedMMQFunction,
    GroupedMMQFunction,
    GroupedMMQPairFunction,
    MMQFunction,
)
from .mmq_cuda import mmq_grad_input_inplace, mmq_inplace

fixed_grouped_mmq = FixedGroupedMMQFunction.apply
grouped_mmb_prepacked = GroupedMMBPrepackedFunction.apply
grouped_mmb_prepacked_pair = GroupedMMBPrepackedPairFunction.apply
grouped_mmq = GroupedMMQFunction.apply
grouped_mmq_pair = GroupedMMQPairFunction.apply
mmq = MMQFunction.apply

__all__ = [
    "fixed_grouped_mmq",
    "grouped_mmb_prepacked",
    "grouped_mmb_prepacked_pair",
    "grouped_mmq",
    "grouped_mmq_pair",
    "mmq",
    "mmq_grad_input_inplace",
    "mmq_inplace",
    "prepack_mmb_weight",
    "unpack_mmb_weight",
]
