"""Neutral metadata for exact MMQ deployment correctness cases.

This module intentionally has no dependency on `bench`. The selected keys come
from the checked-in catalogs and deployment inventory. Each case declares the
workload families that ask it, and a family selects the expert-prior law that
routed operations run under. A key can serve more than one family - `qwen` and
`qwen4-35b` share their expert geometry and their routed shapes - so the caller
names the family it is measuring and the registry never ranks them. No checkpoint is referenced,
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
    # Every workload family that asks this key, sorted. A shared key carries
    # more than one and no member is privileged: the caller names the family it
    # measures, and `sole_family` refuses to guess one.
    families: tuple[str, ...]
    instance: KernelInstance | None
    # Which implementation the public launch selects for this key. GGTensile
    # wins whenever its catalog carries the key. The HIP kernel serves the
    # rest. That asymmetry is deliberate. Everything downstream treats the two
    # the same way.
    implementation: str = "ggtensile"
    # The HIP launch plan when HIP serves the key, else None. It carries the
    # code object, the argument contract and the geometry, so a caller can
    # launch the case without consulting a GGTensile kernel specification.
    plan: LaunchPlan | None = None

    @property
    def sole_family(self) -> str:
        """Return the only family that asks this key.

        A shared key has several, and picking one of them would silently choose
        that family's law, so this raises instead and the caller passes the
        family or the law explicitly.
        """

        if len(self.families) != 1:
            raise ValueError(
                f"{self.identity} serves {list(self.families)}. Name the workload "
                "family or the expert-prior law explicitly"
            )
        return self.families[0]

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
            "ModelFamilies": list(self.families),
        }


_DENSE_WORKLOADS: dict[tuple[str, int, int], tuple[str, ...]] = {
    ("IQ4_NL", 2560, 640): ("qwen3.8",),
    ("IQ4_XS", 512, 2560): ("qwen3.8",),
    ("IQ4_XS", 640, 2560): ("qwen3.8",),
    ("IQ4_XS", 2560, 2560): ("qwen3.8",),
    ("IQ4_XS", 2560, 6144): ("qwen3.8",),
    ("IQ4_XS", 6144, 2560): ("qwen3.8",),
    ("IQ4_XS", 10240, 2560): ("qwen3.8",),
    ("IQ4_XS", 12288, 2560): ("qwen3.8",),
    ("Q2_0", 640, 2560): ("qwen3.8",),
    ("Q2_0", 2560, 640): ("qwen3.8",),
    ("Q2_0", 6144, 2560): ("qwen3.8",),
    ("Q2_0", 10240, 2560): ("qwen3.8",),
    ("Q2_0", 12288, 2560): ("qwen3.8",),
    ("Q3_K", 512, 2048): ("qwen",),
    ("Q3_K", 512, 2560): ("qwen3.8",),
    ("Q3_K", 640, 2560): ("qwen3.8",),
    ("Q3_K", 2048, 4096): ("qwen",),
    ("Q3_K", 2560, 6144): ("qwen3.8",),
    ("Q3_K", 4096, 2048): ("qwen",),
    ("Q3_K", 6144, 2560): ("qwen3.8",),
    ("Q3_K", 8192, 2048): ("qwen",),
    ("Q3_K", 10240, 2560): ("qwen3.8",),
    ("Q3_K", 12288, 2560): ("qwen3.8",),
    ("Q4_0", 2560, 640): ("qwen3.8",),
    ("Q4_K", 512, 2048): ("qwen",),
    ("Q4_K", 512, 2560): ("qwen3.8",),
    ("Q4_K", 640, 2560): ("qwen3.8",),
    ("Q4_K", 2048, 512): ("qwen",),
    ("Q4_K", 2048, 4096): ("qwen",),
    ("Q4_K", 2560, 6144): ("qwen3.8",),
    ("Q4_K", 4096, 2048): ("qwen",),
    ("Q4_K", 6144, 2560): ("qwen3.8",),
    ("Q4_K", 8192, 256): ("qwen4-35b",),
    ("Q4_K", 8192, 2048): ("qwen",),
    ("Q4_K", 10240, 2560): ("qwen3.8",),
    ("Q5_0", 2560, 640): ("qwen3.8",),
    ("Q5_K", 512, 2048): ("qwen",),
    ("Q5_K", 512, 2560): ("qwen3.8",),
    ("Q5_K", 640, 2560): ("qwen3.8",),
    ("Q5_K", 2048, 512): ("qwen",),
    ("Q5_K", 2560, 6144): ("qwen3.8",),
    ("Q5_K", 8192, 2048): ("qwen",),
    ("Q5_K", 248320, 2048): ("qwen4-35b",),
    ("Q5_K", 248320, 2560): ("qwen3.8",),
    ("Q6_K", 512, 2560): ("qwen3.8",),
    ("Q6_K", 640, 2560): ("qwen3.8",),
    ("Q6_K", 2560, 6144): ("qwen3.8",),
    ("Q6_K", 512, 2048): ("qwen4-35b",),
    ("Q6_K", 2048, 4096): ("qwen4-35b",),
    ("Q6_K", 8192, 2048): ("qwen4-35b",),
    ("Q6_K", 248320, 2048): ("qwen",),
    ("Q8_0", 512, 4096): ("deepseek",),
    ("Q8_0", 1024, 4096): ("deepseek",),
    ("Q8_0", 256, 8192): ("qwen4-35b",),
    ("Q8_0", 512, 2048): ("qwen4-35b",),
    ("Q8_0", 2048, 512): ("qwen4-35b",),
    ("Q8_0", 8192, 256): ("qwen4-35b",),
    ("Q8_0", 2048, 4096): ("deepseek",),
    ("Q8_0", 2560, 640): ("qwen3.8",),
    ("Q8_0", 4096, 2048): ("deepseek",),
    ("Q8_0", 4096, 8192): ("deepseek",),
    ("Q8_0", 32768, 1024): ("deepseek",),
    ("Q8_0", 129280, 4096): ("deepseek",),
}

# Every workload family that asks a routed shape, not the family that named it
# first. `qwen` and `qwen4-35b` have the same 256-expert, top-8, 512-wide
# expert geometry, so their gate/up and down shapes are the same keys. The
# membership below follows each checkpoint's expert inventory.
_GROUPED_WORKLOADS: dict[tuple[str, str, int, int], tuple[str, ...]] = {
    ("single", "Q4_K", 2048, 512): ("qwen",),
    ("single", "Q5_K", 2048, 512): ("qwen",),
    ("single", "IQ2_S", 2048, 512): ("qwen", "qwen4-35b"),
    # The Qwen4-35B-A3B down projection of decoder layers 0-23.
    ("single", "IQ2_XS", 2048, 512): ("qwen4-35b",),
    ("single", "IQ3_XXS", 2048, 512): ("qwen4-35b",),
    ("single", "Q2_K", 4096, 2048): ("deepseek",),
    ("single", "Q2_0", 2560, 640): ("qwen3.8",),
    ("single", "Q2_0", 640, 2560): ("qwen3.8",),
    ("pair", "Q3_K", 512, 2048): ("qwen",),
    ("pair", "IQ2_S", 512, 2048): ("qwen", "qwen4-35b"),
    # The Qwen4-35B-A3B gate/up pair of decoder layers 24-31.
    ("pair", "IQ2_XS", 512, 2048): ("qwen4-35b",),
    ("pair", "IQ2_XXS", 512, 2048): ("qwen4-35b",),
    ("pair", "IQ2_XXS", 2048, 4096): ("deepseek",),
    ("pair", "Q2_0", 640, 2560): ("qwen3.8",),
    ("fixed", "Q8_0", 1024, 4096): ("deepseek",),
}


def _geometry(item) -> tuple[str, int, int, int]:
    if item.instance is None:
        raise TypeError("deployment geometry requires a GGTensile instance")
    problem = problem_size_for_instance(item.instance)
    quant = item.instance.problem_type.quant_data_type
    return quant, problem.m, problem.n, problem.k


def grouped_workload(
    operation: str, quant_type: str, out_features: int, in_features: int
) -> tuple[str, ...]:
    """Return every workload family that asks a routed deployment key."""

    kind = (
        "fixed"
        if operation.startswith("Fixed")
        else "pair"
        if operation.endswith("Pair")
        else "single"
    )
    families = _GROUPED_WORKLOADS.get((kind, quant_type, out_features, in_features))
    if families is None:
        raise ValueError(
            f"no workload family for {operation} {quant_type} "
            f"N={out_features} K={in_features}"
        )
    return families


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
            _families_for(entry.operation, entry.quant_type, entry.n, entry.k),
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
    result.extend(
        _prepacked_cases(
            {
                (case.operation, case.quant_type, case.out_features, case.in_features)
                for case in result
            }
        )
    )
    return tuple(result)


# The implementations that are MMQ artifacts: a routed or dense kernel compiled
# from the HIP catalog or produced by GGTensile. The prepacked family is the
# third, and a case that only it serves has no MMQ kernel to select.
MMQ_IMPLEMENTATIONS = ("hip", "ggtensile")


def mmq_cases() -> tuple[DeploymentCase, ...]:
    """Return the public cases an MMQ artifact serves.

    Everything that resolves through the MMQ deployment - the routed rules, the
    exact keys, the launch plan and its tests - reads this rather than the full
    case list, because a prepacked-only key has no MMQ kernel to find.
    """

    return tuple(
        case
        for case in public_deployment_cases()
        if case.implementation in MMQ_IMPLEMENTATIONS
    )


def _prepacked_cases(
    covered: set[tuple[str, str, int, int]],
) -> tuple[DeploymentCase, ...]:
    """Cases that only the prepacked family serves.

    A key with no MMQ record has no case at all, so the prepacked table declares
    the batch sizes its keys are deployed at and they are enumerated here: that is
    what lets `bench/` select such a key and run it through any implementation the
    caller names. A key an MMQ record already serves is not repeated, the other
    implementations fail closed for these cases because no kernel of theirs names
    the key, and each case carries the symbol the launch resolves for its batch,
    so a key that splits its batch range across two rows produces one case per
    batch and not one per row.
    """

    from tools.mmb_kernels import mmb_catalog, select_mmb_kernel

    batches: dict[tuple[str, str, int, int], set[int]] = {}
    for row in mmb_catalog():
        if row.deployed and row.deployed_rows:
            batches.setdefault(row.key, set()).update(row.deployed_rows)
    cases = []
    for key, rows_of_key in batches.items():
        if key in covered:
            continue
        families = _families_for(*key)
        for rows in sorted(rows_of_key):
            spec = select_mmb_kernel(*key, rows)
            cases.append(
                DeploymentCase(
                    operation=key[0],
                    identity=_key_identity(key[0], key[1], rows, key[2], key[3]),
                    symbol=spec.symbol,
                    quant_type=key[1],
                    rows=rows,
                    out_features=key[2],
                    in_features=key[3],
                    families=families,
                    instance=None,
                    plan=None,
                    implementation="mmb",
                )
            )
    return tuple(cases)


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


def _families_for(
    operation: str, quant_type: str, out_features: int, in_features: int
) -> tuple[str, ...]:
    if operation in {"OrdinaryForward", "OrdinaryBackward"}:
        families = _DENSE_WORKLOADS.get((quant_type, out_features, in_features))
        if families is None:
            raise ValueError(
                f"no workload family for {operation} {quant_type} "
                f"N={out_features} K={in_features}"
            )
        return families
    return grouped_workload(operation, quant_type, out_features, in_features)


def resolve_family(case: DeploymentCase, family: str | None) -> str:
    """Return the workload family one case is measured under.

    A shared key carries several families and no member is privileged, so an
    unnamed shared case raises instead of ranking them. Naming a family the key
    does not serve is an error rather than a silent fallback.
    """

    if family is None:
        return case.sole_family
    if family not in case.families:
        raise ValueError(
            f"{case.identity} is not asked by workload family {family!r}. "
            f"It serves {list(case.families)}"
        )
    return family


def resolve_prior(
    case: DeploymentCase,
    family: str | None,
    expert_prior: str | None,
) -> tuple[str, str]:
    """Return `(family, law)` for one routed case.

    The law is either named by the caller or is the named family's own law, and
    a law whose family the key does not serve is rejected: two families share
    their routed shapes, so the law has to match the family explicitly rather
    than by name prefix.
    """

    from tools.workload_prior import (
        LEARNED_PRIOR_FOR_FAMILY,
        PRIOR_FAMILIES,
        parse_expert_prior,
    )

    chosen = resolve_family(case, family)
    if expert_prior is None:
        return chosen, LEARNED_PRIOR_FOR_FAMILY[chosen]
    law_family = PRIOR_FAMILIES[parse_expert_prior(expert_prior)]
    if law_family not in case.families:
        raise ValueError(
            f"{case.identity} is not asked by workload family {law_family!r}. "
            f"It serves {list(case.families)}"
        )
    if law_family != chosen:
        raise ValueError(
            f"{case.identity} was asked for family {chosen!r} with the law of "
            f"{law_family!r}"
        )
    return chosen, expert_prior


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
