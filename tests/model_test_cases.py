"""Descriptors for the dense kernel smoke tests.

The cases carry only the geometry and the quantization type. The weights are
derived from the case identity by `tests.mmq_test_support.synthetic_packed_weight`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DenseMMQTestCase:
    name: str
    quant_type: str
    out_features: int
    in_features: int

    @property
    def id(self) -> str:
        return f"{self.quant_type.lower()}-{self.name}"


QWEN_Q4_DENSE_MMQ_TEST_CASE = DenseMMQTestCase("q4_k", "Q4_K", 512, 2048)
