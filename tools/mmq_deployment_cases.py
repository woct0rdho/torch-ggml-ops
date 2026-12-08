"""Neutral metadata for exact MMQ deployment correctness cases.

This module intentionally has no dependency on `bench`. The selected keys come
from the checked-in catalogs and deployment inventory. Each case declares the
workload family it belongs to, which selects the expert-prior law for routed
operations and is reported with every result. No checkpoint is referenced,
because test and benchmark weights are derived from the case identity.
"""

import hashlib
import os
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from tools.ggtensile.family_registry import (
    instance_hash,
    problem_size_for_instance,
)
from tools.ggtensile.kernel_instance import KernelInstance
from tools.mmq_deployment_spec import (
    IMPLEMENTATION_GGTENSILE,
    deployments,
    kernels,
)
from tools.mmq_launch_plan import LaunchPlan, launch_plan

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_KERNEL_DIR = ROOT / "torch_ggml_ops" / "kernels" / "gfx1151"


@dataclass(frozen=True)
class DeploymentCase:
    operation: str
    identity: str
    symbol: str
    quant_type: str
    rows: int
    out_features: int
    in_features: int
    # The workload family the key belongs to. It selects the expert-prior law
    # for routed operations and is reported with every result.
    family: str
    instance: KernelInstance | None
    # Which implementation the public launch selects for this key. GGTensile
    # wins whenever its catalog carries the key. The HIP control serves the
    # rest. That asymmetry is deliberate. Everything downstream treats the two
    # the same way.
    implementation: str = "ggtensile"
    # The HIP launch plan when HIP serves the key, else None. It carries the
    # code object, the argument contract and the geometry, so a caller can
    # launch the case without consulting a GGTensile kernel specification.
    plan: LaunchPlan | None = None

    def __post_init__(self) -> None:
        """A HIP case launches its plan, so the two cannot name different bodies."""

        if self.plan is not None and self.plan.symbol != self.symbol:
            raise ValueError(
                f"{self.identity} carries {self.plan.symbol} as its plan but "
                f"{self.symbol} as its deployment symbol"
            )

    def to_mapping(self) -> dict[str, object]:
        """Return report-safe route metadata without importing `bench`."""
        return {
            "KernelFamily": self.operation,
            "IdentityHash": self.identity,
            "Symbol": self.symbol,
            "QuantDataType": self.quant_type,
            "M": self.rows,
            "N": self.out_features,
            "K": self.in_features,
            "ModelFamily": self.family,
        }


_DENSE_WORKLOADS: dict[tuple[str, int, int], str] = {
    ("IQ4_NL", 2560, 640): "qwen3.8",
    ("IQ4_XS", 512, 2560): "qwen3.8",
    ("IQ4_XS", 640, 2560): "qwen3.8",
    ("IQ4_XS", 2560, 2560): "qwen3.8",
    ("IQ4_XS", 2560, 6144): "qwen3.8",
    ("IQ4_XS", 6144, 2560): "qwen3.8",
    ("IQ4_XS", 10240, 2560): "qwen3.8",
    ("IQ4_XS", 12288, 2560): "qwen3.8",
    ("Q2_0", 640, 2560): "qwen3.8",
    ("Q2_0", 2560, 640): "qwen3.8",
    ("Q2_0", 6144, 2560): "qwen3.8",
    ("Q2_0", 10240, 2560): "qwen3.8",
    ("Q2_0", 12288, 2560): "qwen3.8",
    ("Q3_K", 512, 2048): "qwen",
    ("Q3_K", 512, 2560): "qwen3.8",
    ("Q3_K", 640, 2560): "qwen3.8",
    ("Q3_K", 2048, 4096): "qwen",
    ("Q3_K", 2560, 6144): "qwen3.8",
    ("Q3_K", 4096, 2048): "qwen",
    ("Q3_K", 6144, 2560): "qwen3.8",
    ("Q3_K", 8192, 2048): "qwen",
    ("Q3_K", 10240, 2560): "qwen3.8",
    ("Q3_K", 12288, 2560): "qwen3.8",
    ("Q4_0", 2560, 640): "qwen3.8",
    ("Q4_K", 512, 2048): "qwen",
    ("Q4_K", 512, 2560): "qwen3.8",
    ("Q4_K", 640, 2560): "qwen3.8",
    ("Q4_K", 2048, 512): "qwen",
    ("Q4_K", 2048, 4096): "qwen",
    ("Q4_K", 2560, 6144): "qwen3.8",
    ("Q4_K", 4096, 2048): "qwen",
    ("Q4_K", 6144, 2560): "qwen3.8",
    ("Q4_K", 8192, 256): "qwen4-35b",
    ("Q4_K", 8192, 2048): "qwen",
    ("Q4_K", 10240, 2560): "qwen3.8",
    ("Q5_0", 2560, 640): "qwen3.8",
    ("Q5_K", 512, 2048): "qwen",
    ("Q5_K", 512, 2560): "qwen3.8",
    ("Q5_K", 640, 2560): "qwen3.8",
    ("Q5_K", 2048, 512): "qwen",
    ("Q5_K", 2560, 6144): "qwen3.8",
    ("Q5_K", 8192, 2048): "qwen",
    ("Q5_K", 248320, 2048): "qwen4-35b",
    ("Q5_K", 248320, 2560): "qwen3.8",
    ("Q6_K", 512, 2560): "qwen3.8",
    ("Q6_K", 640, 2560): "qwen3.8",
    ("Q6_K", 2560, 6144): "qwen3.8",
    ("Q6_K", 512, 2048): "qwen4-35b",
    ("Q6_K", 2048, 4096): "qwen4-35b",
    ("Q6_K", 8192, 2048): "qwen4-35b",
    ("Q6_K", 248320, 2048): "qwen",
    ("Q8_0", 512, 4096): "deepseek",
    ("Q8_0", 1024, 4096): "deepseek",
    ("Q8_0", 256, 8192): "qwen4-35b",
    ("Q8_0", 512, 2048): "qwen4-35b",
    ("Q8_0", 2048, 512): "qwen4-35b",
    ("Q8_0", 8192, 256): "qwen4-35b",
    ("Q8_0", 2048, 4096): "deepseek",
    ("Q8_0", 2560, 640): "qwen3.8",
    ("Q8_0", 4096, 2048): "deepseek",
    ("Q8_0", 4096, 8192): "deepseek",
    ("Q8_0", 32768, 1024): "deepseek",
    ("Q8_0", 129280, 4096): "deepseek",
}

_GROUPED_WORKLOADS: dict[tuple[str, str, int, int], str] = {
    ("single", "Q4_K", 2048, 512): "qwen",
    ("single", "Q5_K", 2048, 512): "qwen",
    ("single", "IQ2_S", 2048, 512): "qwen",
    ("single", "Q2_K", 4096, 2048): "deepseek",
    ("single", "Q2_0", 2560, 640): "qwen3.8",
    ("single", "Q2_0", 640, 2560): "qwen3.8",
    ("pair", "Q3_K", 512, 2048): "qwen",
    ("pair", "IQ2_S", 512, 2048): "qwen",
    ("pair", "IQ2_XXS", 512, 2048): "qwen",
    ("pair", "IQ2_XXS", 2048, 4096): "deepseek",
    ("pair", "Q2_0", 640, 2560): "qwen3.8",
    ("fixed", "Q8_0", 1024, 4096): "deepseek",
}


def _geometry(item) -> tuple[str, int, int, int]:
    if item.instance is None:
        raise TypeError("deployment geometry requires a GGTensile instance")
    problem = problem_size_for_instance(item.instance)
    quant = item.instance.problem_type.quant_data_type
    return quant, problem.m, problem.n, problem.k


def grouped_workload(
    operation: str, quant_type: str, out_features: int, in_features: int
) -> str:
    """Return the workload family of a routed deployment key."""

    kind = (
        "fixed"
        if operation.startswith("Fixed")
        else "pair"
        if operation.endswith("Pair")
        else "single"
    )
    family = _GROUPED_WORKLOADS.get((kind, quant_type, out_features, in_features))
    if family is None:
        raise ValueError(
            f"no workload family for {operation} {quant_type} "
            f"N={out_features} K={in_features}"
        )
    return family


@cache
def public_deployment_cases() -> tuple[DeploymentCase, ...]:
    """One case per resolved public problem, whichever path serves it."""

    items = kernels()
    result: list[DeploymentCase] = []
    for entry in deployments(items):
        kernel = items[entry.kernel_index]
        implementation = (
            "ggtensile" if entry.implementation == IMPLEMENTATION_GGTENSILE else "hip"
        )
        identity = (
            instance_hash(kernel.instance)
            if kernel.instance is not None
            else _key_identity(
                entry.operation, entry.quant_type, entry.m, entry.n, entry.k
            )
        )
        case = DeploymentCase(
            entry.operation,
            identity,
            kernel.symbol,
            entry.quant_type,
            entry.m,
            entry.n,
            entry.k,
            _family_for(entry.operation, entry.quant_type, entry.n, entry.k),
            kernel.instance,
            implementation,
        )
        result.append(
            replace(
                case,
                plan=launch_plan(
                    entry.operation,
                    entry.quant_type,
                    entry.m,
                    entry.n,
                    entry.k,
                    kernel.symbol,
                ),
            )
            if implementation == "hip"
            else case
        )
    return tuple(result)


def _key_identity(operation: str, quant_type: str, rows: int, n: int, k: int) -> str:
    return hashlib.sha256(
        f"{operation}|{quant_type}|{rows}|{n}|{k}".encode()
    ).hexdigest()[:16]


@cache
def case_for_key(
    operation: str, quant_type: str, rows: int, n: int, k: int
) -> DeploymentCase:
    """Return the deployed case for one exact key."""

    for case in public_deployment_cases():
        if (
            case.operation == operation
            and case.quant_type == quant_type
            and case.rows == rows
            and case.out_features == n
            and case.in_features == k
        ):
            return case
    raise ValueError(
        f"no deployed case for {operation} {quant_type} M={rows} N={n} K={k}"
    )


def _family_for(
    operation: str, quant_type: str, out_features: int, in_features: int
) -> str:
    if operation in {"OrdinaryForward", "OrdinaryBackward"}:
        family = _DENSE_WORKLOADS.get((quant_type, out_features, in_features))
        if family is None:
            raise ValueError(
                f"no workload family for {operation} {quant_type} "
                f"N={out_features} K={in_features}"
            )
        return family
    return grouped_workload(operation, quant_type, out_features, in_features)


def public_artifact_path(case: DeploymentCase, root: Path | None = None) -> Path:
    configured = root or Path(
        os.environ.get("GGTENSILE_PUBLIC_CODE_OBJECT_ROOT", PUBLIC_KERNEL_DIR)
    )
    if configured.is_file():
        return configured
    roots = (configured, configured / "gfx1151")
    for candidate_root in roots:
        candidate = candidate_root / f"{case.symbol}.hsaco"
        if candidate.is_file():
            return candidate
    return roots[0] / f"{case.symbol}.hsaco"


def operation_counts() -> dict[str, int]:
    return {
        operation: sum(
            case.operation == operation for case in public_deployment_cases()
        )
        for operation in sorted({case.operation for case in public_deployment_cases()})
    }
