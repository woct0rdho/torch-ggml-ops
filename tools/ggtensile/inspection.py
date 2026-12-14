"""Unified ELF and disassembly inspection for all GGTensile kernel families."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tools.abi import KernelAbi

from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    DerivedBatchedBackwardState,
)
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    DerivedBatchedForwardState,
)
from .family_registry import abi_for_instance, instance_name
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from .grouped_mmq_bwd_pair_physical import derive_grouped_backward_pair_physical_plan
from .grouped_mmq_bwd_pair_spec import (
    DerivedGroupedBackwardPairState,
    GroupedBackwardPairKernelSpec,
)
from .grouped_mmq_bwd_physical import derive_grouped_backward_physical_plan
from .grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardKernelSpec,
)
from .grouped_mmq_fwd_model import (
    GroupedForwardProblem,
    GroupedWeightStaging,
)
from .grouped_mmq_fwd_pair_model import GroupedForwardPairProblem
from .grouped_mmq_fwd_pair_spec import (
    DerivedGroupedForwardPairState,
    GroupedForwardPairKernelSpec,
)
from .grouped_mmq_fwd_spec import DerivedGroupedForwardState, GroupedForwardKernelSpec
from .identity import KernelFamily
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import BackwardKernelSpec, DerivedBackwardState
from .mmq_fwd_physical import (
    DecodedWeightLdsPhysicalPlan,
    Q3FullWeightTiledLdsPhysicalPlan,
    SignedInt8SmallMTiledLdsPhysicalPlan,
    SignedInt8WaveNTiledLdsPhysicalPlan,
)
from .mmq_fwd_physical_q6 import Q6StructuredPhysicalPlan
from .mmq_fwd_spec import DerivedForwardState, ForwardKernelSpec
from .model import (
    BatchedBackwardProblem,
    BatchedForwardProblem,
    GroupedBackwardProblem,
    KernelInstance,
    ProblemSize,
)
from .physical_resources import PhysicalResourceUsage
from .schema import require
from .toolchain import Toolchain
from .validation import validate_instance


class InspectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArtifactInspection:
    kernel_name: str
    code_object_version: int
    target: str
    kernarg_segment_size: int
    wavefront_size: int
    max_flat_workgroup_size: int
    lds_num_bytes: int
    vgpr_count: int
    sgpr_count: int
    private_segment_bytes: int
    vgpr_spill_count: int
    sgpr_spill_count: int
    max_vgpr_index: int
    max_sgpr_index: int
    wmma_count: int
    barrier_count: int
    valu_issue_count: int
    valu_operation_count: int
    vopd_count: int
    vmem_count: int
    lds_count: int
    wait_count: int
    clause_count: int
    delay_alu_count: int
    buffer_gl0_inv_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "KernelName": self.kernel_name,
            "CodeObjectVersion": self.code_object_version,
            "Target": self.target,
            "KernargSegmentSize": self.kernarg_segment_size,
            "WavefrontSize": self.wavefront_size,
            "MaxFlatWorkgroupSize": self.max_flat_workgroup_size,
            "LdsNumBytes": self.lds_num_bytes,
            "NumVgpr": self.vgpr_count,
            "NumSgpr": self.sgpr_count,
            "PrivateSegmentBytes": self.private_segment_bytes,
            "VgprSpillCount": self.vgpr_spill_count,
            "SgprSpillCount": self.sgpr_spill_count,
            "MaxVgprIndex": self.max_vgpr_index,
            "MaxSgprIndex": self.max_sgpr_index,
            "StaticWmmaCount": self.wmma_count,
            "StaticBarrierCount": self.barrier_count,
            "StaticValuIssueCount": self.valu_issue_count,
            "StaticValuOperationCount": self.valu_operation_count,
            "StaticVopdCount": self.vopd_count,
            "StaticVmemCount": self.vmem_count,
            "StaticLdsCount": self.lds_count,
            "StaticWaitCount": self.wait_count,
            "StaticClauseCount": self.clause_count,
            "StaticDelayAluCount": self.delay_alu_count,
            "StaticBufferGl0InvCount": self.buffer_gl0_inv_count,
        }


@dataclass(frozen=True)
class _InspectionExpectation:
    abi: KernelAbi
    resources: PhysicalResourceUsage
    flat_workgroup_size: int
    wavefront_size: int
    expected_wmmas: int
    expected_barriers: int
    allow_getpc: bool = False


def _backward_static_wmma_count(state: DerivedBackwardState) -> int:
    geometry = state.spec.geometry
    count = (
        geometry.matrix_instruction[5]
        * geometry.matrix_instruction[6]
        * geometry.depth_u
        // 16
    )
    if state.spec.pipeline.decoded_b_pipeline:
        count *= 1 + int(state.contract.problem_size.n > geometry.depth_u)
    return count


def forward_static_wmma_count(state: DerivedForwardState) -> int:
    physical = state.physical_plan
    if isinstance(physical, Q6StructuredPhysicalPlan):
        return 8 * physical.layout.output_tile_rows
    if isinstance(physical, Q3FullWeightTiledLdsPhysicalPlan):
        return 128
    if isinstance(physical, DecodedWeightLdsPhysicalPlan):
        return 32
    if isinstance(physical, SignedInt8WaveNTiledLdsPhysicalPlan):
        return 2 * state.kernel_spec.geometry.depth_u
    if isinstance(physical, SignedInt8SmallMTiledLdsPhysicalPlan):
        return physical.layout.activation_rows // 2
    raise TypeError(f"unsupported forward physical plan {type(physical).__name__}")


def _backward_static_barrier_count(state: DerivedBackwardState) -> int:
    pipeline = state.spec.pipeline
    if pipeline.decoded_b_pipeline:
        return 1 + int(state.contract.problem_size.n > state.spec.geometry.depth_u)
    return 3 if pipeline.prefetches_next_packed_tile else 2


def _expectation_for_instance(instance: KernelInstance) -> _InspectionExpectation:
    _, abi = abi_for_instance(instance)
    family = instance.family
    problem = instance.problem
    spec = instance.kernel_spec
    quant_type = instance.problem_type.quant_data_type

    if family is KernelFamily.OrdinaryForward:
        if not (
            isinstance(problem, ProblemSize) and isinstance(spec, ForwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, ProblemSize) and isinstance(spec, ForwardKernelSpec)"
            )
        state = DerivedForwardState.from_problem_spec(problem, quant_type, spec)
        physical = state.physical_plan
        barriers = (
            4
            if isinstance(
                physical,
                (
                    Q6StructuredPhysicalPlan,
                    DecodedWeightLdsPhysicalPlan,
                    Q3FullWeightTiledLdsPhysicalPlan,
                ),
            )
            else 2 * spec.geometry.depth_u // 32
            if isinstance(physical, SignedInt8WaveNTiledLdsPhysicalPlan)
            else 2
            if isinstance(physical, SignedInt8SmallMTiledLdsPhysicalPlan)
            else 0
        )
        return _InspectionExpectation(
            abi=abi,
            resources=state.resources,
            flat_workgroup_size=state.num_threads,
            wavefront_size=state.contract.wavefront_size,
            expected_wmmas=forward_static_wmma_count(state),
            expected_barriers=barriers,
        )

    if family is KernelFamily.OrdinaryBackward:
        if not (
            isinstance(problem, ProblemSize) and isinstance(spec, BackwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, ProblemSize) and isinstance(spec, BackwardKernelSpec)"
            )
        state = DerivedBackwardState.from_problem_spec(problem, quant_type, spec)
        physical = derive_backward_physical_plan(state)
        barriers = _backward_static_barrier_count(state) + int(
            quant_type in ("IQ2_S", "IQ2_XXS") and physical.lds.codebook_in_lds
        )
        return _InspectionExpectation(
            abi=abi,
            resources=physical.resources,
            flat_workgroup_size=spec.geometry.num_threads,
            wavefront_size=spec.geometry.wavefront_size,
            expected_wmmas=_backward_static_wmma_count(state),
            expected_barriers=barriers,
            allow_getpc=quant_type in ("IQ2_S", "IQ2_XXS"),
        )

    if family is KernelFamily.GroupedForward:
        if not (
            isinstance(problem, GroupedForwardProblem)
            and isinstance(spec, GroupedForwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, GroupedForwardProblem) and isinstance( spec, GroupedForwardKernelSpec )"
            )
        state = DerivedGroupedForwardState.from_problem_spec(problem, spec)
        iq2_s_full = (
            spec.weight_staging is GroupedWeightStaging.GroupedIQ2SFullWeightLds
        )
        if iq2_s_full:
            wmmas = 64
        else:
            row_tiles = sum(spec.row_dispatch.body_row_tiles)
            wmmas = (20 if quant_type == "Q2_K" else 4) * row_tiles
        return _InspectionExpectation(
            abi=abi,
            resources=state.physical_plan.resources,
            flat_workgroup_size=math.prod(spec.geometry.work_group),
            wavefront_size=state.contract.wavefront_size,
            expected_wmmas=wmmas,
            expected_barriers=4,
            allow_getpc=iq2_s_full,
        )

    if family is KernelFamily.GroupedBackward:
        if not (
            isinstance(problem, GroupedBackwardProblem)
            and isinstance(spec, GroupedBackwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, GroupedBackwardProblem) and isinstance( spec, GroupedBackwardKernelSpec )"
            )
        state = DerivedGroupedBackwardState.from_problem_spec(problem, spec)
        physical = derive_grouped_backward_physical_plan(state)
        wmmas = _backward_static_wmma_count(state.primary)
        inter_tile_barrier = int(
            not spec.ownership.is_row_tasks
            and (
                spec.compute.pipeline.decoded_b_pipeline
                or spec.compute.pipeline.prefetches_next_packed_tile
            )
        )
        barriers = (
            _backward_static_barrier_count(state.primary)
            + inter_tile_barrier
            + int(
                quant_type in ("IQ2_S", "IQ2_XXS")
                and physical.primary.lds.codebook_in_lds
            )
        )
        if state.secondary is not None:
            wmmas += _backward_static_wmma_count(state.secondary)
            barriers += _backward_static_barrier_count(state.secondary)
        return _InspectionExpectation(
            abi=abi,
            resources=physical.resources,
            flat_workgroup_size=spec.compute.geometry.num_threads,
            wavefront_size=spec.compute.geometry.wavefront_size,
            expected_wmmas=wmmas,
            expected_barriers=barriers,
            allow_getpc=quant_type in ("IQ2_S", "IQ2_XXS"),
        )

    if family is KernelFamily.GroupedForwardPair:
        if not (
            isinstance(problem, GroupedForwardPairProblem)
            and isinstance(spec, GroupedForwardPairKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, GroupedForwardPairProblem) and isinstance( spec, GroupedForwardPairKernelSpec )"
            )
        state = DerivedGroupedForwardPairState.from_problem_spec(problem, spec)
        return _InspectionExpectation(
            abi=abi,
            resources=state.physical_plan.resources,
            flat_workgroup_size=math.prod(spec.geometry.work_group),
            wavefront_size=state.contract.wavefront_size,
            expected_wmmas=2 * spec.geometry.macro_tile[0],
            expected_barriers=8,
            allow_getpc=quant_type in ("IQ2_S", "IQ2_XXS"),
        )

    if family is KernelFamily.GroupedBackwardPair:
        if not (
            isinstance(problem, GroupedBackwardPairProblem)
            and isinstance(spec, GroupedBackwardPairKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, GroupedBackwardPairProblem) and isinstance( spec, GroupedBackwardPairKernelSpec )"
            )
        state = DerivedGroupedBackwardPairState.from_problem_spec(problem, spec)
        physical = derive_grouped_backward_pair_physical_plan(state)
        geometry = spec.compute.geometry
        policy = spec.projection_policy
        wmmas = (
            2
            * geometry.matrix_instruction[5]
            * geometry.matrix_instruction[6]
            * geometry.depth_u
            // 16
        )
        if policy.split_full_tiles:
            wmmas *= 2
        inter_tile_barrier = int(
            not spec.route_ownership.is_row_tasks
            and policy.dual_lds
            and policy.pipeline_k
        )
        barriers = (
            2
            + 2 * (not policy.dual_lds)
            + 2 * policy.split_full_tiles
            + 2 * policy.pipeline_k
            + inter_tile_barrier
            + int(
                quant_type in ("IQ2_S", "IQ2_XXS")
                and physical.ordinary.lds.codebook_in_lds
            )
        )
        return _InspectionExpectation(
            abi=abi,
            resources=physical.ordinary.resources,
            flat_workgroup_size=geometry.num_threads,
            wavefront_size=geometry.wavefront_size,
            expected_wmmas=wmmas,
            expected_barriers=barriers,
            allow_getpc=quant_type in ("IQ2_S", "IQ2_XXS"),
        )

    if family is KernelFamily.BatchedForward:
        if not (
            isinstance(problem, BatchedForwardProblem)
            and isinstance(spec, BatchedForwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, BatchedForwardProblem) and isinstance( spec, BatchedForwardKernelSpec )"
            )
        state = DerivedBatchedForwardState.from_problem_spec(problem, spec)
        return _InspectionExpectation(
            abi=abi,
            resources=state.physical.resources,
            flat_workgroup_size=state.ordinary.num_threads,
            wavefront_size=state.contract.wavefront_size,
            expected_wmmas=spec.macro_tile_tokens // 2,
            expected_barriers=2,
        )

    if family is KernelFamily.BatchedBackward:
        if not (
            isinstance(problem, BatchedBackwardProblem)
            and isinstance(spec, BatchedBackwardKernelSpec)
        ):
            raise InspectionError(
                "failed requirement: isinstance(problem, BatchedBackwardProblem) and isinstance( spec, BatchedBackwardKernelSpec )"
            )
        state = DerivedBatchedBackwardState.from_problem_spec(problem, spec)
        return _InspectionExpectation(
            abi=abi,
            resources=state.physical.resources,
            flat_workgroup_size=spec.compute.geometry.num_threads,
            wavefront_size=spec.compute.geometry.wavefront_size,
            expected_wmmas=_backward_static_wmma_count(state.ordinary),
            expected_barriers=_backward_static_barrier_count(state.ordinary),
        )

    raise TypeError(f"unsupported kernel family {family!r}")


def inspect_artifact(
    instance: KernelInstance,
    code_object: Path,
    toolchain: Toolchain,
    *,
    expected_wmma_count: int | None = None,
    expected_barrier_count: int | None = None,
) -> ArtifactInspection:
    validate_instance(instance)
    if not code_object.is_file():
        raise InspectionError(f"code object does not exist: {code_object}")
    expectation = _expectation_for_instance(instance)
    readelf = toolchain.readelf_output(code_object)
    disassembly = toolchain.disassembly_output(code_object)
    elf_metadata = metadata(readelf)
    kernel_name = instance_name(instance)
    kernel = kernel_metadata(elf_metadata, kernel_name)
    disassembled = instructions(disassembly)

    require(
        elf_value(readelf, "ABI Version") == "3",
        'failed requirement: elf_value(readelf, "ABI Version") == "3"',
        error_type=InspectionError,
    )
    require(
        elf_value(readelf, "Flags").endswith("gfx1151"),
        'failed requirement: elf_value(readelf, "Flags").endswith("gfx1151")',
        error_type=InspectionError,
    )
    require(
        global_function_symbols(readelf) == {kernel_name},
        "failed requirement: global_function_symbols(readelf) == {kernel_name}",
        error_type=InspectionError,
    )

    resources = expectation.resources
    expected_metadata = {
        ".kernarg_segment_size": expectation.abi.segment_size,
        ".kernarg_segment_align": expectation.abi.segment_alignment,
        ".group_segment_fixed_size": resources.lds_bytes,
        ".private_segment_fixed_size": resources.private_bytes,
        ".max_flat_workgroup_size": expectation.flat_workgroup_size,
        ".wavefront_size": expectation.wavefront_size,
        ".vgpr_count": resources.vgprs,
        ".sgpr_count": resources.sgprs,
        ".vgpr_spill_count": resources.vgpr_spills,
        ".sgpr_spill_count": resources.sgpr_spills,
    }
    for field, value in expected_metadata.items():
        require(
            kernel.get(field) == value,
            "failed requirement: kernel.get(field) == value",
            error_type=InspectionError,
        )
    require(
        kernel.get(".uses_dynamic_stack", False) is False,
        'failed requirement: kernel.get(".uses_dynamic_stack", False) is False',
        error_type=InspectionError,
    )
    require(
        metadata_arguments(kernel) == expectation.abi.metadata_arguments,
        "failed requirement: metadata_arguments(kernel) == expectation.abi.metadata_arguments",
        error_type=InspectionError,
    )

    mnemonics = tuple(instruction.split(None, 1)[0] for instruction in disassembled)
    wmma_count = sum(
        mnemonic in {"v_wmma_f32_16x16x16_bf16", "v_wmma_i32_16x16x16_iu8"}
        for mnemonic in mnemonics
    )
    barrier_count = mnemonics.count("s_barrier")
    vopd_count = sum(" :: " in instruction for instruction in disassembled)
    valu_issue_count = sum(
        mnemonic.startswith("v_") and not mnemonic.startswith("v_wmma_")
        for mnemonic in mnemonics
    )
    vmem_count = sum(
        mnemonic.startswith(("global_", "flat_", "buffer_", "scratch_"))
        and mnemonic != "buffer_gl0_inv"
        for mnemonic in mnemonics
    )
    lds_count = sum(mnemonic.startswith("ds_") for mnemonic in mnemonics)
    wait_count = sum(mnemonic.startswith("s_waitcnt") for mnemonic in mnemonics)
    clause_count = mnemonics.count("s_clause")
    delay_alu_count = mnemonics.count("s_delay_alu")
    buffer_gl0_inv_count = mnemonics.count("buffer_gl0_inv")

    expected_wmmas = (
        expectation.expected_wmmas
        if expected_wmma_count is None
        else expected_wmma_count
    )
    expected_barriers = (
        expectation.expected_barriers
        if expected_barrier_count is None
        else expected_barrier_count
    )
    require(
        wmma_count == expected_wmmas,
        "failed requirement: wmma_count == expected_wmmas",
        error_type=InspectionError,
    )
    require(
        barrier_count == expected_barriers,
        "failed requirement: barrier_count == expected_barriers",
        error_type=InspectionError,
    )
    require(
        not any(mnemonic.startswith("scratch_") for mnemonic in mnemonics),
        'failed requirement: not any(mnemonic.startswith("scratch_") for mnemonic in mnemonics)',
        error_type=InspectionError,
    )

    call_mnemonics = {
        mnemonic
        for mnemonic in mnemonics
        if "call" in mnemonic
        or mnemonic in {"s_getpc_b64", "s_setpc_b64", "s_swappc_b64"}
    }
    if expectation.allow_getpc:
        call_mnemonics.discard("s_getpc_b64")
    require(
        not call_mnemonics,
        "failed requirement: not call_mnemonics",
        error_type=InspectionError,
    )

    max_vgpr = max_register_index(disassembly, "v")
    max_sgpr = max_register_index(disassembly, "s")
    vgpr_count = integer(kernel, ".vgpr_count")
    sgpr_count = integer(kernel, ".sgpr_count")
    require(
        max_vgpr < vgpr_count,
        "failed requirement: max_vgpr < vgpr_count",
        error_type=InspectionError,
    )
    require(
        max_sgpr < sgpr_count,
        "failed requirement: max_sgpr < sgpr_count",
        error_type=InspectionError,
    )

    return ArtifactInspection(
        kernel_name=kernel_name,
        code_object_version=5,
        target="gfx1151",
        kernarg_segment_size=integer(kernel, ".kernarg_segment_size"),
        wavefront_size=integer(kernel, ".wavefront_size"),
        max_flat_workgroup_size=integer(kernel, ".max_flat_workgroup_size"),
        lds_num_bytes=integer(kernel, ".group_segment_fixed_size"),
        vgpr_count=vgpr_count,
        sgpr_count=sgpr_count,
        private_segment_bytes=integer(kernel, ".private_segment_fixed_size"),
        vgpr_spill_count=integer(kernel, ".vgpr_spill_count"),
        sgpr_spill_count=integer(kernel, ".sgpr_spill_count"),
        max_vgpr_index=max_vgpr,
        max_sgpr_index=max_sgpr,
        wmma_count=wmma_count,
        barrier_count=barrier_count,
        valu_issue_count=valu_issue_count,
        valu_operation_count=valu_issue_count + vopd_count,
        vopd_count=vopd_count,
        vmem_count=vmem_count,
        lds_count=lds_count,
        wait_count=wait_count,
        clause_count=clause_count,
        delay_alu_count=delay_alu_count,
        buffer_gl0_inv_count=buffer_gl0_inv_count,
    )


def metadata(readelf: str) -> Mapping[str, Any]:
    marker = "AMDGPU Metadata:\n        ---\n"
    start = readelf.index(marker) + len("AMDGPU Metadata:\n        ")
    end = readelf.index("\n...\n", start) + len("\n...")
    parsed = yaml.safe_load(readelf[start:end])
    if not isinstance(parsed, Mapping):
        raise InspectionError("AMDGPU metadata is not a mapping")
    return parsed


def kernel_metadata(metadata: Mapping[str, Any], kernel_name: str) -> Mapping[str, Any]:
    kernels = metadata.get("amdhsa.kernels")
    if not isinstance(kernels, list) or len(kernels) != 1:
        raise InspectionError("metadata must contain exactly one kernel")
    kernel = kernels[0]
    if not isinstance(kernel, Mapping) or kernel.get(".name") != kernel_name:
        raise InspectionError("metadata kernel name does not match KernelSpecKey")
    return kernel


def metadata_arguments(
    kernel: Mapping[str, Any],
) -> tuple[tuple[object, object, object, object, object], ...]:
    arguments = kernel.get(".args")
    if not isinstance(arguments, list):
        return ()
    return tuple(
        (
            argument.get(".name"),
            argument.get(".offset"),
            argument.get(".size"),
            argument.get(".value_kind"),
            argument.get(".value_type"),
        )
        for argument in arguments
        if isinstance(argument, Mapping)
    )


def integer(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int:
        raise InspectionError(f"metadata field {key} is not an integer")
    return value


def elf_value(readelf: str, field: str) -> str:
    match = re.search(rf"^\s*{re.escape(field)}:\s*(.+?)\s*$", readelf, re.MULTILINE)
    if match is None:
        raise InspectionError(f"cannot find ELF field {field}")
    return match.group(1)


def global_function_symbols(readelf: str) -> set[str]:
    return set(
        re.findall(
            r"^\s*\d+:\s+[0-9a-f]+\s+\d+\s+FUNC\s+GLOBAL\s+PROTECTED\s+\d+\s+(\S+)\s*$",
            readelf,
            re.MULTILINE,
        )
    )


def instructions(disassembly: str) -> tuple[str, ...]:
    result = []
    for line in disassembly.splitlines():
        if not line.startswith("\t") or "//" not in line:
            continue
        result.append(line.split("//", 1)[0].strip())
    if not result:
        raise InspectionError("artifact disassembly contains no instructions")
    return tuple(result)


def max_register_index(disassembly: str, prefix: str) -> int:
    values: list[int] = []
    pattern = re.compile(rf"\b{prefix}(?:\[(\d+):(\d+)\]|(\d+))\b")
    for match in pattern.finditer(disassembly):
        values.extend(int(value) for value in match.groups() if value is not None)
    return max(values, default=-1)
